# Temporal Trust Region:數學可行性分析(2026-12-14 21:00;21:27 依獨立審查修訂，見 §9;只做 CPU 分析與推導，沒有新的 GPU 訓練)

**一句話:** 全域 reference 約束管不住偏離的時間分布(可行集允許全部偏離集中在一秒，峰值可達全域值的 30 倍)。數學上可行、又能沿用既有控制器的候選設計(尚未有實驗支持),是用「單一乘子、對每秒單調」的峰值敏感泛函:冪平均 $M_q$(q = 2 或 4)、CVaR₅,或 body / tail 兩區約束。其中 $M_2 = G\sqrt{T/S_{pr}}$,等於把全域預算按有效時間支撐自動縮小。純粹懲罰「集中度」的正則項(例如對均勻分布的 KL)不單調，可以靠在偏離小的秒數**增加**偏離來降低，所以不建議單獨使用。

- 資料標示:本文所有數字都是 REAL:固定狀態量測(`results/temporal_profile.json`、`results/trust_region_numbers.json`)、24 prompt 面板，以及 §5 用到的 D1b rollouts(seed 45);沒有 toy 數字。
- 與品質的關係都是**跨 checkpoint 的相關**(n = 10),方法、學習率、樣本數、seed 都不同，不能解讀為因果。
- 本文不宣稱任何收斂或嚴格滿足約束的保證(外部審查第 5 點)。

## 1. 設定與記號
- 訓練目標(與 T3_PREREG 相同):$\mathcal L(\theta)=\mathcal L_{\text{policy}}(\theta)+c\,D(\theta)$。
- 第 t 秒的 reference 偏離(t = 0, …, T−1,T = 30;每秒 25 個 latent frame,固定狀態上 30 秒全部是 RM 有效秒):
  $$D_t(\theta)=\mathbb E_{s}\Big[\tfrac{1}{|F_t|\,C}\textstyle\sum_{f\in F_t}\lVert v_\theta(x_{t_s},\tau_s,c_s)_f-v_{\text{ref}}(\cdot)_f\rVert^2\Big]\ \ge 0 .$$
- 全域偏離 $G=\tfrac1T\sum_t D_t$(各秒 frame 數相同，所以就是 nft_loss 的遮罩平均 $D$)。
- 時間分布 $p_t=D_t/\sum_s D_s$;Rényi 熵 $H_q(p)=\tfrac{1}{1-q}\log\sum_t p_t^q$;有效時間支撐 $S_q=e^{H_q}$。
  - $S_1=e^{H}$(本文 $S_{\exp}$),$S_2=1/\sum_t p_t^2$(participation ratio $S_{pr}$);均勻分布時 $S_q=T$。
- 尾段占比 $T_5=\sum_{t\ge 25}p_t$(均勻 = 1/6)。

## 2. 四類約束
| 類型 | 約束 | 乘子數 | 等效的每秒懲罰權重 $c_t$($\nabla\mathcal L=\nabla\mathcal L_{\text{policy}}+\sum_t c_t\nabla D_t$) |
|---|---|---|---|
| (G) 全域 | $G\le\varepsilon$ | 1 | $c_t=\lambda/T$(與 t 無關) |
| (P) 分區 | $\tfrac{1}{|B_k|}\sum_{t\in B_k}D_t\le\varepsilon_k$,k = 1..K | K | $c_t=\lambda_{k(t)}/|B_{k(t)}|$ |
| (T) 逐時間 | $D_t\le\varepsilon_t$,∀t | T = 30 | $c_t=\lambda_t$ |
| (R) 集中度正則 | 加 $\mu\,\Omega(p)$ | 0 或 1 | $c_t=\mu\,\partial\Omega/\partial D_t$ |
| (Q) 冪平均 / CVaR | $M_q=(\tfrac1T\sum_t D_t^q)^{1/q}\le\varepsilon$,或 $\mathrm{CVaR}_k=\tfrac1k\sum_{\text{前 }k\text{ 大}}D_t\le\varepsilon$ | 1 | $c_t=\tfrac{\lambda}{T}(D_t/M_q)^{q-1}$;CVaR 為 $\lambda/k$ 乘以「t 屬於前 k 大」 |

- 每一類都只是**把既有 reference 項的時間權重換掉**:(G) 是均勻權重，其他類型把權重放到偏離大的地方。所以實作上只需在 nft_loss 內把 frame 對應到秒(程式已有 `idx` / `bins`),不需要新的網路或新的取樣。
- (Q) 的梯度推導:$\partial M_q/\partial D_t=\tfrac1T D_t^{q-1}M_q^{1-q}$;CVaR 是凸、分段線性，次梯度為 $1/k$ 乘以前 k 大的指示函數(Rockafellar & Uryasev 2000 的 CVaR 表示)。

## 3. 命題與證明
**命題 1(可行集的包含關係與峰值上界)。** 對任何 $D\in\mathbb R_{\ge0}^T$:
$$G\le M_q\le M_{q'}\le\max_t D_t\le T\,G\qquad(1\le q\le q'),\qquad \mathrm{CVaR}_k\le\tfrac{T}{k}G,\qquad M_q\le T^{1-1/q}G .$$
- 證明:冪平均不等式給出 $M_q$ 對 q 單調;$\max_t D_t\le\sum_t D_t=TG$;$\sum_tD_t^q$ 在 $\{D\ge0,\ \sum_tD_t=TG\}$ 上是凸函數，最大值在頂點，也就是全部質量集中於一秒時:$(\tfrac1T(TG)^q)^{1/q}=T^{1-1/q}G$。CVaR 的前 k 大平均 ≤ 總和 / k。∎
- 推論:若各類使用同一個 ε,則可行集 (T) ⊂ (Q, 任何 q) ⊂ (G)。在 (G) 下,單秒偏離最多可達 30ε;A6 實際的最大秒為全域值的 7.0 倍(s42:4.64e-2 / 6.66e-3)。

**命題 2(冪平均 = 全域 × 有效支撐修正)。** 若 $G>0$,
$$M_q=G\Big(\tfrac{T}{S_q}\Big)^{1-1/q},\qquad\text{特別地 }M_2=G\sqrt{T/S_{pr}} .$$
- 證明:$D_t=TGp_t$,所以 $M_q=TG(\tfrac1T\sum_t p_t^q)^{1/q}=G\,T^{1-1/q}e^{\frac{1-q}{q}H_q}=G(T/S_q)^{1-1/q}$。∎
- 數值檢查：所有 68 個 checkpoint 的 $M_2$ 與 $G\sqrt{T/S_{pr}}$ 相對差 ≤ 3e-16。
- 讀法:$M_q\le\varepsilon$ 等於「全域預算 $G\le\varepsilon(S_q/T)^{1-1/q}$」,也就是偏離越集中，允許的全域偏離越小。q = 1 回到 (G),q → ∞ 變成 (T) 的 max 版本。

**命題 3(純集中度正則不單調)。** 令 $\Omega_{KL}=\mathrm{KL}(p\,\Vert\,u)=\sum_t p_t\log p_t+\log T$,$S=\sum_s D_s$,則
$$\frac{\partial\Omega_{KL}}{\partial D_t}=\frac{\log p_t+H(p)}{S}.$$
- 證明:$\partial p_s/\partial D_t=(\delta_{st}-p_s)/S$,代入 $\partial\Omega/\partial p_s=\log p_s+1$,並用 $\sum_s p_s=1$ 消去常數項即得。∎
- 所以凡是 $p_t<e^{-H}$(低於「典型」水準)的秒，梯度為負:**增加**這些秒的偏離會降低正則值。這類正則可以靠在所有秒注入均勻漂移來滿足(DDPO 就是全域偏離大、分布幾乎均勻的例子)。
- 結論:(R) 只能與 (G) 或 (Q) 一起用，不能單獨當 trust region。$M_q$ 與 CVaR 對每個 $D_t$ 都單調不減、對 D 是凸的，沒有這個問題。

**命題 4(局部二次模型下，全域懲罰只能縮放、不能改變時間形狀)。** 設在 reference 附近 $D_t(\theta)\approx\delta^\top H_t\delta$($\delta=\theta-\theta_{\text{ref}}$,$H_t\succeq0$,$H=\sum_tH_t\succ0$),policy 目標線性化為 $-g^\top\delta$(g 固定)。則
- 全域懲罰 $-g^\top\delta+c\sum_tD_t$ 的最小點是 $\delta^*(c)=\tfrac{1}{2c}H^{-1}g$,所以 $D_t(\delta^*)=\tfrac{1}{4c^2}g^\top H^{-1}H_tH^{-1}g$,時間分布 $p_t$ **與 c 無關**。
- 逐秒權重 $\sum_t c_tD_t$ 的最小點是 $\tfrac12(\sum_tc_tH_t)^{-1}g$;只要 $c_t$ 不全相等，形狀一般會改變。$M_2$ 約束對應 $c_t\propto D_t$,會把權重放到偏離大的秒。
- 證明：一階條件 $-g+2c H\delta=0$(或 $-g+2\sum_tc_tH_t\delta=0$)直接解出。∎
- 讀法:在這個近似下,收緊全域預算(調 ε 或 c)只會等比例縮小每秒的偏離，不能降低集中度。要改變形狀，必須讓權重隨時間變化。
- 限制：這是平衡點的結論。實際訓練(AdamW、非平穩的 g、有限步數)不在平衡點，所以實測的形狀仍可能隨訓練長度改變(例如 A6 在第 320 次更新(1280 個樣本)的 $T_5$ 是 0.54–0.58,在第 640 次更新(2560 個樣本)是 0.70–0.74)。更直接的反例是小位移的 A6(lr 2.5e-6,G = 1.4e-4):$T_5$ = 0.34,與 A3 相同。實測的形狀強烈依賴位移大小，所以命題 4 不能拿來預測 PDA6 相對於 A6 終點的形狀。PDA6 是否改變形狀，要與「同 G 的未約束 A6」比較(`update_scale/T3_TEMPORAL_PREREG.md` §9)。

## 4. 估計與控制的可行性
- **雜訊:** 每次更新的 $\hat D_t$ 只用到 1/T 的 frame;若 frame 誤差近似獨立，逐秒估計的 SE 約為全域的 $\sqrt T\approx5.5$ 倍;區塊 $B_k$ 約為 $\sqrt{T/|B_k|}$ 倍。25 / 5 秒分區時,body 約 1.1 倍,tail 約 $\sqrt6\approx2.4$ 倍(實際取決於 rollout 間相關，未量)。
- **max 的偏誤:** 用雜訊估計值的最大值當約束，期望值偏高。獨立常態近似下的上界是 $\sigma\sqrt{2\log T}$(T = 30 時為 2.61σ;30 個獨立常態最大值的實際期望約 2.04σ)。所以 (T) 的 plug-in 版本會系統性過度約束。CVaR₅ 對偏離最大的 5 秒取平均，可以降低這個偏誤。
- **控制器:** PDA6 已經用單一乘子在對數空間做 dual ascent($c\leftarrow\mathrm{clip}(c\,e^{k\,\mathrm{clip}(\hat D/\varepsilon-1,\pm0.2)})$)。(Q)、CVaR 或兩區 (P) 只需要 1–2 個同型控制器。(T) 需要 30 個互相耦合的控制器，在這種雜訊下預期難以穩定(未實驗)。
- **沒有保證:** θ 的問題非凸，primal-dual 方法在此只是啟發式(相關做法：TRPO 的 KL trust region,Schulman et al. 2015;CPO,Achiam et al. 2017;RCPO,Tessler et al. 2019;PID Lagrangian,Stooke et al. 2020;擴散模型的 KL 正則微調,DPOK,Fan et al. 2023)。這些文獻的「時間」多指 MDP 步或去噪步；本文的 t 是**音訊時間**,這是本文的設定，不是它們的結果。

## 5. 為什麼 A6 會把偏離集中在尾段(機制，描述性)
- RB2(見 RB8_DIVERSITY.md v1.1):對耦合矩陣為 W 的獎勵成分,A6 的單步期望更新是 A3 的 $m=(1-\lambda)+\lambda\ell$ 倍，其中局部比 $\ell=T\,\mathrm{tr}W/\mathbf 1^\top W\mathbf 1$。
  - 前提：線性化、未飽和;假設 S(W 與 g 在整條軌跡上固定);兩臂的比例常數相同;只講單步的期望更新;$\mathbf 1^\top W\mathbf 1\le0$ 時 ℓ 沒有界或沒有定義。
  - RB2 講的是獎勵成分的更新倍數，不是逐秒的速度場偏離。「A6 的更新會往每秒獎勵變異大、局部性高的地方集中」是由它延伸出的**假說**,不是推論。
- 實測(D1b rollouts,seed 45):
  - 只用兩個 checkpoint 共同的 34 個 prompt 組(A3 另有 10 組，見審查 m4)。
  - 在 A3_2560 的 rollouts 上,prompt 內 RM 每秒獎勵變異的尾段 5 秒占比為 0.394(均勻 0.167;用全部 44 組為 0.386)。
  - 這個變異剖面與 A6 − A3 偏離剖面(19 個配對 seed 平均)的 Spearman ρ = 0.76,與 A3 自己的偏離剖面 ρ = 0.74(44 組時為 0.81 / 0.82)。
  - 鑑別力低：兩個偏離剖面彼此的 ρ 就有 0.90,30 個逐秒點也有序列相關;而且 rollouts 來自已訓練的 checkpoint,不是 reference。所以這個檢查分不出「A6 特有的放大」與「兩者共有的尾段傾向」。
  - 在 A6_2560 的 rollouts 上，尾段占比降到 0.173:A6 訓練後，尾段的獎勵變異變小(和它幾乎消除尾段靜音與淡出一致)。
- 讀法(描述):A3 本身的偏離也偏向尾段($T_5$ = 0.35),與 RM 獎勵變異的時間分布一致;A6 的 $T_5$ 是 0.74。「A6 的局部項放大了這個傾向」符合上面的假說，但這裡的資料無法單獨證明。

## 6. 實測:各類泛函在現有 checkpoint 上的值(REAL)
| checkpoint | G | $M_2$ | max | CVaR₅ | tail 區 | body 區 | $T_5$ | PQ |
|---|---|---|---|---|---|---|---|---|
| A3 lr 1e-5 2560 s42 | 9.4e-4 | 1.1e-3 | 3.4e-3 | 1.9e-3 | 1.8e-3 | 7.7e-4 | 0.32 | 7.377 |
| A6 lr 1e-5 2560 s42 | 6.7e-3 | 1.2e-2 | 4.6e-2 | 2.8e-2 | 2.8e-2 | 2.4e-3 | 0.70 | 7.258 |
| DDPO A1 lr 3e-4 2560 s42 | 5.3e-3 | 5.3e-3 | 6.6e-3 | 6.2e-3 | 5.3e-3 | 5.3e-3 | 0.17 | 7.658 |
| A3 lr 4e-5 640 | 5.4e-4 | 5.9e-4 | 1.6e-3 | 9.3e-4 | 9.3e-4 | 4.7e-4 | 0.29 | 7.449 |
| A6 lr 4e-5 640 | 8.7e-3 | 1.7e-2 | 6.2e-2 | 3.7e-2 | 3.7e-2 | 3.1e-3 | 0.71 | 7.116 |
| A3 lr 2.5e-6 640 | 1.4e-4 | 1.6e-4 | 4.7e-4 | 2.8e-4 | 2.8e-4 | 1.1e-4 | 0.33 | 7.496 |
| A6 lr 2.5e-6 640 | 1.4e-4 | 1.7e-4 | 4.8e-4 | 2.9e-4 | 2.9e-4 | 1.1e-4 | 0.34 | 7.492 |
| A3 lr 1e-5 2560 s46 | 8.0e-4 | 9.5e-4 | 3.0e-3 | 1.7e-3 | 1.6e-3 | 6.4e-4 | 0.34 | 7.612 |
| A6 lr 1e-5 2560 s46 | 6.5e-3 | 1.3e-2 | 4.9e-2 | 2.9e-2 | 2.9e-2 | 2.1e-3 | 0.74 | 7.134 |
| R0A6 2560 s46 | 1.3e-3 | 1.3e-3 | 1.5e-3 | 1.5e-3 | 1.0e-3 | 1.4e-3 | 0.13 | 7.698 |

- 標籤中的 640 / 2560 是 rollout 樣本數(每次更新 4 個樣本，即 160 / 640 次更新)。
- 與 PQ 的 Spearman(n = 10,相關不是因果):G −0.49,$M_2$ −0.50,$M_4$ −0.60,CVaR₅ −0.60,tail 區 −0.60,max −0.66;body 區只有 −0.24。
  - 這個排序完全由 4 個 A6 點帶動。拿掉 A6(n = 6)後:G +0.54,$M_2$ +0.54,$M_4$ +0.14,CVaR₅ +0.14,max −0.09。
  - 審查以 checkpoint 為單位重抽,ρ(max) − ρ(G) 的 95% 區間為 [−0.62, 0.00]。
  - 結論：在這 10 點上 A6 與其他方法分得開，但各泛函之間的差異在雜訊範圍內，不能說「越偏重峰值越相關」。
- 在 (G) 下,DDPO A1 與 A6 的全域偏離相近(5.3e-3 對 6.7e-3),但 max 差 7 倍,PQ 是 7.66 對 7.26(10 點中最高的是 R0A6 7.70,最低的是 A6 lr 4e-5 7.12)。
- R0A6 是 credit 端的修正(尾段 credit 改用 body 代表),它的 max(1.5e-3)甚至低於 A3(3.0e-3)。在逐秒或 max 約束下,R0A6 比 A3 更保守。

## 7. 可行性結論與建議設計(只是設計，沒有執行)
1. **(G) 全域約束(PDA6 現行做法):** 能壓低整體偏離，但可行集不限制形狀。預期 PDA6 的全域偏離會降。$T_5$ 必然隨位移變小而下降(見 §3 命題 4 的限制),所以要與「同 G 的未約束 A6」比較，才能判斷形狀有沒有改變。這正是第 5 項要在 T3 完成後檢查的事(見 `update_scale/T3_TEMPORAL_PREREG.md`)。
2. **建議一：單乘子的 $M_2$ 或 CVaR₅ 約束。** 對每秒單調、對 D 凸、1 個乘子，可沿用 PDA6 的控制器;梯度就是把 reference 項的時間權重改為 $\propto D_t$(q = 2)或「偏離最大的 5 秒」的指示函數。CVaR₅ 對 max 的估計偏誤較小。
3. **建議二:body / tail 兩區約束(K = 2)。** 直接對應已知的失敗位置；兩個乘子;tail 乘子的估計雜訊約為全域的 $\sqrt6\approx2.4$ 倍(body 約 1.1 倍)。缺點是分區事先固定。
4. **不建議:** 30 個逐秒約束(雜訊大、max 偏誤、控制器耦合);單獨的集中度正則(命題 3)。
5. **與 credit 的關係:** R0A6 從 credit 端移除尾段的局部訊號，trust region 從正則端限制尾段漂移。兩者都改善集中度，但 R0A6 也改變了被最佳化的目標。是否值得兩者並用，要另案設計(需要 GPU 預算，本次不提交)。

## 8. 限制
- 固定狀態只有 8 個 prompt × 2 個 rollout × 8 個去噪 timestep;逐秒剖面只有 seed 家族層級的 CI,單一 checkpoint 沒有逐秒 CI(量測時沒有存每個狀態的逐秒值)。
- 與品質的關係只有 10 個 checkpoint,而且混雜方法、學習率、樣本數、seed 與卡型。
- 機制檢查用的是 seed 45 的 D1b rollouts(34 個共同 prompt 組),不是固定狀態;只能說「時間分布一致」,而且鑑別力低(§5)。
- 估計雜訊的放大倍數是獨立誤差近似，沒有直接量。

## 9. 審查修訂紀錄(21:27)
- 獨立審查:`update_scale/INDEPENDENT_REVIEW_TEMPORAL.md`(獨立 Claude agent),ADOPT WITH FIXES。
  - 命題 1–4 的數學正確;程式數字獨立重算一致。
- 本文處理的項目:
  - m1:§6 的「越偏重峰值越相關」改為「A6 與其他方法分開，泛函之間的差異在雜訊內」,並列出拿掉 A6 後的值(作者重算一致)。
  - m2:分區雜訊改為 $\sqrt{T/|B_k|}$。
  - m3:命題 4 的限制加入 lr 2.5e-6 的反例。
  - m4:機制檢查改用 34 個共同 prompt 組(作者重算:0.394,ρ 0.76 / 0.74,兩剖面 ρ 0.90,與審查一致)。
  - m5:RB2 補上前提，「所以」改為假說。
  - style s3–s8:用語、convexity 一句、max 的期望值。
- MAJOR M1(T3 追加登記的讀法)在 `update_scale/T3_TEMPORAL_PREREG.md` §9 處理。
