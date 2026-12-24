# Temporal Trust-Region DiffusionNFT:文獻與原創性審查(2026-12-14)

**一句話結論:** 在查到的文獻裡，沒有人把「參考偏離按輸出的時間位置拆開，再用峰值敏感的聚合(冪平均 M_p 或 CVaR)當 trust region」用在擴散或 flow 模型的 RL 微調上。但方法的每個零件都有前作：用速度場 MSE 當 reference 偏離、對數空間的自適應係數、max 與平均 KL 的 trust region 之爭、逐 token 加權的 KL(論文自己稱為「局部自適應 trust region」)、以及用 p-norm 或 KS 函數把許多局部約束聚合成一條。最危險的最接近前作是 **MORPH**(Zenodo,2026-12-02):它在音樂 flow matching 上把 KL 按樂段拆開，並用 dual 更新維持 trust-region 預算，但各段用同樣權重做算術平均。

## 標示規則
- **【明寫】**:論文原文寫的，附章節、式號、圖表號(由 arXiv HTML、ar5iv 或官方 PDF 查到)。
- **【摘要】**:只在摘要或官方頁面層級查證，沒讀全文。
- **【推斷】**:我的推論，不是任何論文的結論。
- **【無法查證】**:找不到來源，或來源無法讀取。
- 檢索日期 2026-12-14。用 WebSearch 與 WebFetch 檢索英文文獻，沒有系統性檢索中文文獻，也沒有逐一翻閱 2026 年各會議論文集。「沒找到」不等於「不存在」(見 §8 限制)。

---

## 0. 被比對的方法(精確陳述)
- 第 t 秒的參考偏離:$D_t=\mathbb E\,[\text{第 }t\text{ 秒 latent frame 上的 }\lVert v_\theta-v_{\text{ref}}\rVert^2\text{ 平均}]$,t = 1..30。
- 全域偏離:$G=\sum_t a_tD_t$。
- 峰值敏感泛函有兩種:
  - 冪平均 $M_p=(\sum_ta_tD_t^p)^{1/p}$,主要用 p = 2;
  - $\mathrm{CVaR}_k$:偏離最大的 k = 5 秒的平均。
- 單一乘子 c,在對數空間做 dual ascent:$c\leftarrow c\,\exp(k\,\mathrm{clip}(\hat D/\varepsilon-1,\pm0.2))$,讓偏離維持在目標值。
- 基底演算法是 DiffusionNFT。DiffusionNFT 本身沒有 reference 項(§1.3),所以 reference 項是我們加上的。

---

## 1. 擴散 / flow 模型 RL 微調中的 KL 與 reference 正則

### 1.1 總表

| 論文 | reference 項 | 沿什麼維度拆分 | 聚合方式 | 係數 | 出處 |
|---|---|---|---|---|---|
| DDPO(Black et al. 2023) | **無** KL | — | — | — | 【明寫】App. C:"Unlike DPOK, we do not employ KL regularization";App. A 改用人工挑選劣化前的 checkpoint;§4.3 用 PPO 式 clipping 實作 trust region,App. D.1 clip range 1e-4。https://arxiv.org/abs/2305.13301 |
| DPOK(Fan et al. 2023,NeurIPS) | 逐去噪步 KL 加總 | 去噪步 | 等權相加 | 固定 β | 【明寫】Lemma 4.2、式 (7):輸出 KL ≤ 各步 KL 的期望總和;式 (8) 為 β Σ_t KL;式 (9) 為實用梯度;§5.3、圖 4:KL 同時提高 reward 與美學分數。https://arxiv.org/abs/2305.16381 |
| DiffusionNFT(Zheng et al. 2025,ICLR 2026) | **無** KL 或 reference 懲罰 | — | — | — | 【明寫】§3.2 式 (5):$v^+=(1-\beta)v_{old}+\beta v_\theta$,$v^-=(1+\beta)v_{old}-\beta v_\theta$;全文沒有 KL 項;§3.3 對取樣策略做 EMA soft update(Alg. 1 第 14 步);§3.3 adaptive loss weighting,§4.4、圖 9 顯示 w(t) = 1 − t 會崩潰。https://arxiv.org/abs/2509.16117 |
| Flow-GRPO(Liu et al. 2025) | 逐去噪步 KL;閉式解 ∝ 速度差平方 | 去噪步 | 對樣本與步數均勻平均(1/G、1/T) | 固定 β | 【明寫】§4 式 (5);式 (9) 之後(未編號):$D_{KL}=\frac{\Delta t}{2}(\frac{\sigma_t(1-t)}{2t}+\frac1{\sigma_t})^2\lVert v_\theta-v_{ref}\rVert^2$;§5.3、圖 6:"The KL penalty effectively suppresses reward hacking";§1 宣稱 KL "is not empirically equivalent to early stopping"。https://arxiv.org/abs/2505.05470 |
| ReFL / ImageReward(Xu et al. 2023) | 預訓練 denoising loss 當正則 | — | — | 固定 | 【明寫】§3:"regularize with pre-training loss",式 (3)。https://arxiv.org/abs/2304.05977 |
| DRaFT(Clark et al. 2023,ICLR 2024) | LoRA scaling(插值回預訓練)、early stopping;KL 只列為選項 | — | — | — | 【明寫】§5.2 "Scaling and Mixing LoRA Weights";App. B.8 列出 KL 選項，並說每個 KL 權重都要重訓是缺點;§5.1 reward hacking 導致多樣性崩塌。https://arxiv.org/abs/2309.17400 |
| DanceGRPO(Xue et al. 2025) | 預設**不用** KL | 隨機抽部分去噪步 | — | — | 【明寫】§2.2:去掉 KL "minimal performance differences",但沒有消融;§3.6 消融 timestep 比例。https://arxiv.org/abs/2505.07818 |
| MusicRL(Cideron et al. 2024) | 逐 token、對整個 codebook 的 KL,沿序列加總 | 自回歸 token | 加總 | α(論文沒給數值) | 【明寫】§3.2 "a KL regularized version of the REINFORCE algorithm";reward 是整段分數，quality 分數取前 20 秒與後 20 秒的平均;正則項沒有按時間分配。https://arxiv.org/abs/2402.04229 |
| ORW-CFM-W2(Fan et al. 2025,ICLR) | **速度場 MSE** $\alpha\lVert v_{ft}-v_{ref}\rVert^2$,理由是 W2 上界 | 均勻 t ~ U(0,1) | 全域平均 | **固定** α | 【明寫】§4.4 Theorem 3、式 (9):$W_2^2\le e^{2L}\int_0^1\mathbb E\lVert v^{\theta_1}-v^{\theta_2}\rVert^2ds$;§4.5 式 (10);沒有空間或位置加權。https://arxiv.org/abs/2502.06061 |
| ADRPO(Fan et al. 2025,NeurIPS) | W2 或 KL,係數依 advantage 調整 | **每個樣本** | — | 依樣本自適應 | 【摘要】高 advantage 樣本放鬆、低 advantage 樣本收緊。https://arxiv.org/abs/2510.18053 |
| Centered Reward Distillation(Zhu et al. 2026) | $\beta\,\mathbb E[\lambda(t)\lVert v_\theta-v_\phi\rVert^2]$ | 去噪步權重 λ(t)(實驗設為 1) | 平均 | 依樣本 reward 自適應 | 【明寫】§3.3 式 (8)(10)。https://arxiv.org/abs/2603.14128 |
| DFR(Passaro et al. 2026) | 指出 reverse KL 在 flow 模型中等於「速度場 ℓ2 懲罰」 | — | — | — | 【摘要】批評這種懲罰「間接約束取樣動態，而不是直接作用在生成分布上」。https://arxiv.org/abs/2610.24897 |
| TempFlow-GRPO(He et al. 2025,ICLR 2026) | 有 KL,但**沒有**按步數重新加權;只有 policy 項按雜訊大小加權 | 去噪步 | — | 固定 β | 【明寫】§4.1.2 式 (7):$w_t=\mathrm{Norm}(\sigma_t\sqrt{\Delta t})$;式 (2) 有 KL;App. A.2 β = 0.001 / 0.004。https://arxiv.org/abs/2508.04324 |
| Dense reward view(Yang et al. 2024,ICML) | 在 DPO 式目標中加入沿去噪步的時間折扣 | 去噪步 | — | — | 【摘要】加重早期去噪步的權重。https://arxiv.org/abs/2402.08265 |
| TDPO-R(Zhang et al. 2024,ICML) | 每個去噪步的 temporal critic,加上 critic 神經元 reset | 去噪步 | — | — | 【摘要】宣稱比 KL 更能減輕 overoptimization。https://arxiv.org/abs/2402.08552 |
| VideoAlign / Flow-DPO(Liu et al. 2025) | Diffusion-DPO 延伸出的 timestep 相依 $\beta_t=\beta(1-t)^2$ | 去噪步 | — | 依 timestep 排程 | 【明寫】§4.2 式 (6) 與 "Discussion on β_t":這個排程 "leading to reward hacking and visual artifacts";表 3;最後改用常數 β(§5.2、圖 6)。https://arxiv.org/abs/2501.13918 |
| GARDO(He et al. 2025) | 只對高不確定性的樣本正則，並定期更新 reference | 樣本 | — | 閘控 | 【摘要】https://arxiv.org/abs/2512.24138 |

### 1.2 按「輸出空間位置或時間片段」分配 reference 預算的做法

| 論文 | 做法 | 與我們的差別 | 出處 |
|---|---|---|---|
| **MORPH**(Meng,Zenodo 2026-12-02,單一作者預印本，未經同儕審查) | 音樂 flow matching 的 GRPO/PPO 類方法。把每個隨機 flow action 按**樂段**(依 downbeat 與段落邊界)拆成正交區塊;對每段算閉式 Gaussian KL,再除以該段維度數 $d_b$ 做正規化;用 dual 變數維持 KL 預算 | 各段權重相同(算術平均)。論文明說正規化的目的是讓長度不同的樂段 "receive the same trust-region pressure at the same value of λ";dual 是線性投影更新，不在對數空間;沒有 max、冪平均或 CVaR;以樂段為單位，不是逐秒;KL 定義在 SDE transition 上，不是 DiffusionNFT 的 forward-process 速度 MSE | 【明寫】式 (7)(8)、Proposition 1、App. Theorem 3 與式 (27);式 (15) $L=L_{BT}+\lambda L_{KL}+\dots$;其後的 dual 更新 $\lambda\leftarrow[\lambda+\eta(L_{KL}-\varepsilon_{KL})]_+$ "maintains a trust-region budget"。https://zenodo.org/records/24751671(DOI 10.5281/zenodo.24751671) |
| Focus-N-Fix(Xing et al. 2025,CVPR) | 在影像**空間**用遮罩約束：遮罩外的輸出要和預訓練模型(同 prompt、同雜訊)的輸出一致 | 遮罩是二值的，由外部偵測器決定，不隨偏離大小自適應;約束放在最終輸出上(DRaFT 式)，不在速度場上;β 固定 | 【明寫】§3.2 式 (2):$\beta\lVert(1-\mathcal M(\hat I_0))\odot(\hat I_0-\hat I)\rVert_F$;App. B:β = 1e-3 / 5e-4。https://arxiv.org/abs/2501.06481 |
| DenseDPO(Wu et al. 2025,NeurIPS) | 影片每 1 秒片段的偏好標註 | 把 **reward 或偏好**定位到時間片段，不是 reference 預算 | 【摘要】https://arxiv.org/abs/2506.03517 |
| FPO(Yao et al. 2025,TTS) | 只在出問題的語音片段計算偏好 loss | 定位的是 **loss 或 credit**,不是正則 | 【摘要】https://arxiv.org/abs/2502.02950 |

**§1 結論**
- 「按 diffusion timestep 分配 KL」**有**前作。
  - 【明寫】DPOK 的逐步加總;Flow-GRPO 的均勻平均;CRD 的 λ(t);Flow-DPO 的 β_t 排程。
  - 其中 Flow-DPO 是**反例**:非均勻的 timestep 排程導致 reward hacking。
- 「按輸出位置分配」**有**兩個前作：一個是空間的二值遮罩(Focus-N-Fix),一個是音樂樂段的均勻 KL 預算(MORPH)。
- 【推斷 + 檢索結果】沒找到任何擴散、flow 或音訊 RL 論文對輸出位置的偏離做**峰值敏感聚合**(冪平均、CVaR、max)。

---

## 2. LLM RLHF:逐 token / 逐位置的 KL 控制與預算分配

| 論文 | 內容 | 出處 |
|---|---|---|
| Ziegler et al. 2019 | 式 (2):$R=r-\beta\log(\pi/\rho)$。§2.2 用 **"log-space proportional controller"**:$e_t=\mathrm{clip}((KL-KL_{target})/KL_{target},\pm0.2)$,$\beta_{t+1}=\beta_t(1+K_\beta e_t)$,$K_\beta=0.1$。控制的是序列層級的全域 KL | 【明寫】https://arxiv.org/abs/1909.08593 |
| PPO(Schulman et al. 2017) | §4 式 (8):adaptive KL penalty,KL 太小時 β 減半、太大時加倍;"we found that the KL penalty performed worse than the clipped surrogate objective"(表 1) | 【明寫】https://arxiv.org/abs/1707.06347 |
| Qi et al. 2025(ICLR) | **逐位置 β_t**。圖 1(§2.2):aligned 與 base 模型的逐 token KL "significantly higher in the first few tokens";§4.1 式 (3) 的 token-wise constrained objective 用逐位置 β_t;§4.2 設 β_1 = 0.5、β_2..5 = 2、之後 0.1;式 (5) 的梯度權重 $2\sigma(\beta_t\Delta_t)$ 在偏離變大時自動降低;App. D.3 把它解讀成逐 token 加權 KL 的 RL 目標 | 【明寫】https://arxiv.org/abs/2406.05946 |
| URIAL(Lin et al. 2023) | §2.2、圖 2–4:alignment 前後只有 5–8% 的 token 位置發生偏移，多為 stylistic token,而且集中在前段位置;KL 隨位置遞減 | 【明寫】https://arxiv.org/abs/2312.01552 |
| Sparse but Critical(Meng et al. 2026,ICLR) | §2.2、圖 2:RLVR 後 DAPO 有 >83%、SimpleRL 有 >98% 的位置 JS 散度接近 0;§3.2、表 1:把約 5%(SimpleRL)到 10%(DAPO)的高偏離 token 換回 base 的選擇，準確率就退回 base 水準;§2.2:限制較嚴的 SimpleRL "resulting in more tightly concentrated changes" | 【明寫】https://arxiv.org/abs/2603.22446 |
| TDPO(Zeng et al. 2024) | 每個 token 的 forward KL 約束 | 【摘要】https://arxiv.org/abs/2404.11999 |
| SparsePO(Christopoulou et al. 2024) | 學出逐 token 的遮罩，同時加權 KL 與 reward | 【摘要】https://arxiv.org/abs/2410.05102 |
| **TwDPO**(Huang et al. 2026) | §2.4.1 式 (7):$r-\beta|y|\sum_ta^t\log(\pi/\pi_{ref})$,$a^t$ 由 attention 決定。小節標題就叫 **"Token-weighted KL penalty enables locally-adaptive trust region"** | 【明寫】https://arxiv.org/abs/2605.21883 |
| Se-DPO(Zhao et al. 2026) | "token credit" 依每個 token 的 implicit reward 調整該 token 的 KL 正則 | 【摘要】https://arxiv.org/abs/2608.09568 |
| KL-Cov(Cui et al. 2025) | §4.2 式 (13)(14):**只對 covariance 最大的前 k 比例 token** 加 KL(k = 2e-3 / 2e-4)。這在形式上和「只罰前 k 名」的 CVaR 同型，但挑選準則不同 | 【明寫】https://arxiv.org/abs/2505.22617 |
| TROLL(Becker et al. 2025,ICLR 2026) | 用可微投影把 clipping 換成 token-level KL trust region | 【摘要】https://arxiv.org/abs/2510.03817 |
| **Trust Region Masking**(Xu et al. 2025) | Theorems 4.4–4.6 依賴**逐 token KL 的最大值**(式 11);Prop. 4.8:序列 KL 無法界住 max token KL;§4.5:"controlling the average token KL is insufficient";§6.2 遮罩 $\mathbb I[\max_tD_{KL}\le\delta]$;§7 圖 3:只用 max 或只用平均都失敗，兩者並用才穩定。注意這裡的 KL 是 rollout 策略對訓練策略，不是對 reference | 【明寫】https://arxiv.org/abs/2512.23075 |

**§2 結論**
- 「KL 集中在少數位置」在 LLM 已有充分記錄(Qi 圖 1、URIAL、Sparse but Critical)。
- 逐 token 加權的 KL(位置排程、attention 權重、學出的遮罩、只罰 top-k)也都有前作。TwDPO 甚至直接把它命名為局部自適應 trust region。
- 「max 而不是平均」的 token-level 理論也有(TRM)。
- 【推斷】我們不能宣稱「發現偏離集中」或「逐位置加權 KL」本身是新的。可宣稱新的只有兩點：在音訊擴散上**逐秒**觀測到這個現象，以及**權重 ∝ 當下偏離大小**的冪平均或 CVaR 聚合。

---

## 3. 約束 RL 中的 power-mean / ℓp / max / CVaR 型約束

| 論文 | 內容 | 出處 |
|---|---|---|
| RCPO(Tessler et al. 2019,ICLR) | 式 (4) 是 Lagrangian;Alg. 1 第 10 行 $\lambda\leftarrow\Gamma_\lambda[\lambda+\eta_1(J_C-\alpha)]$;Assumption 3 是多時間尺度。只有**單一純量**約束，沒有討論聚合 | 【明寫】https://arxiv.org/abs/1805.11074 |
| PID Lagrangian(Stooke et al. 2020,ICML) | §5.1 式 (22):傳統更新等於積分控制;§5.3 Alg. 2 是 PID 版;更新是**加法式，不在對數空間**;§7 式 (25)(26) 讓控制器對 reward 尺度不變;只處理單一 cost,多約束沒有展開 | 【明寫】https://arxiv.org/abs/2007.03964 |
| Chow et al. 2018(JMLR 18) | 對**累積 cost** 加 CVaR 或機率約束，CVaR 取的是軌跡隨機性造成的分布 | 【摘要】https://jmlr.org/papers/v18/15-636.html |
| CPPO(Ying et al. 2022,IJCAI) | CVaR 約束的 PPO | 【摘要】摘要沒寫明 CVaR 作用在哪個隨機變數上，未驗證。https://arxiv.org/abs/2206.04436 |
| TERM(Li et al. 2021,ICLR) | tilt t 讓 loss 在平均(t → 0)與 max(t → +∞)之間內插，可視為 superquantile(CVaR)的平滑近似 | 【摘要】https://arxiv.org/abs/2007.01162 |
| 結構最佳化的應力約束聚合 | 把每個元素的局部應力約束用 **p-norm / p-mean 或 KS(Kreisselmeier–Steinhauser)函數**聚成一條全域約束;Le et al. 2010 提出正規化 p-norm 與自適應正規化;文獻也指出單一聚合約束「無法有效控制局部應力」 | 【明寫】書目:Le, Norato, Bruns, Ha, Tortorelli, *Struct. Multidisc. Optim.* 41:605–620(2010),https://doi.org/10.1007/s00158-009-0440-y。內容描述來自二手來源;Le 2010、Duysinx & Sigmund 1998、Yang & Chen 1996、KS 1979 的原文都沒讀，**章節號無法查證** |
| LSE 合併多個 CBF 約束(2025) | 用 log-sum-exp 把多個安全約束合成一條 | 【摘要】https://arxiv.org/abs/2505.00671 |
| CVaR 的凸表示(Rockafellar & Uryasev 2000,*J. Risk*) | CVaR 的最小化表示 | 【無法查證】定理編號與卷期沒有逐字核對。https://www.risk.net/journal-risk/2161159/optimization-conditional-value-risk |

**§3 結論**
- 「對多個子約束取 p-norm 或 log-sum-exp,再配一個乘子」在工程最佳化是**經典做法**(應力約束聚合)。TERM 也是「平均到 max」連續內插的標準工具。
- 在 RL 裡沒找到用這種方式聚合**逐位置 KL 或 reference 偏離**的例子。
- 【推斷】safe RL 的 CVaR 是對**隨機性**(軌跡回報分布)取尾部;我們的 CVaR_k 是對**確定的索引集合**(30 個秒)取前 k 名平均，數學上就是「前 k 大分量的平均」，是一個凸、對每秒單調的範數型函數。兩者名稱相同但物件不同，報告中要寫清楚，避免審稿人以為是風險敏感 RL。

---

## 4. Trust region 的形狀：非均勻 / 逐座標 trust region,以及「只改步長、不改方向」的條件

| 論文 | 內容 | 出處 |
|---|---|---|
| **TRPO**(Schulman et al. 2015) | §3 Theorem 1、式 (8)(9):理論下界用的是 $D_{KL}^{\max}$(對 state 取 max);§4 式 (11) 是 max-KL 約束，因為 "impractical to solve due to the large number of constraints",改用式 (12) 的平均 KL 啟發式;§8.1、圖 4:max-KL(只在 cart-pole 上可行)"learned somewhat more slowly",結論是平均 KL "has a similar effect" | 【明寫】https://arxiv.org/abs/1502.05477 |
| TRPO App. C | 搜尋方向由 $Ax=g$ 解出(A 是平均 KL 的 Hessian 或 Fisher),步長 $\beta=\sqrt{2\delta/s^\top As}$。**方向與 δ 無關，只有步長依賴 δ** | 【明寫】https://arxiv.org/abs/1502.05477 |
| Natural gradient(Kakade 2001,NIPS 14,pp. 1531–1538) | 最陡上升方向由 Fisher 度量決定($F^{-1}\nabla\eta$);度量是逐 state Fisher 依 state 分布加權的平均 | 【摘要】式號沒有逐字核對。https://papers.nips.cc/paper/2073-a-natural-policy-gradient |
| Differentiable Trust Region Layers(Otto et al. 2021) | 對**每個 state 個別**施加 trust region(式 (2) 對所有 s);mean 與 covariance 分開設界(式 (3)(4));§3 指出 TRPO/PPO 用的是期望 KL 而不是 max KL;**沒有**比較逐 state 與平均的消融 | 【明寫】https://arxiv.org/abs/2101.09207 |
| MDPO(Tomar et al. 2020) | 鏡像下降觀點;"explicitly enforcing the trust-region constraint is not necessary for TRPO's performance gains" | 【摘要】https://arxiv.org/abs/2005.09814 |
| Implementation Matters(Engstrom et al. 2020) | 程式層級的最佳化大幅影響 trust region 是否真的被維持 | 【摘要】https://arxiv.org/abs/2005.12729 |
| GSPO(Zheng et al. 2025) | 把 importance ratio 與 clipping 從 token 層級移到**序列層級** | 【摘要】https://arxiv.org/abs/2507.18071 |
| TRM、TROLL | 見 §2:max token KL 與 token-level trust region | 同上 |

**「全域懲罰只改步長、不改方向」:文獻與推斷**
- 【明寫】TRPO App. C:二次近似下，預算 δ 只決定沿 $A^{-1}g$ 的步長。所以「收緊全域預算不改變方向」本身就是 natural gradient 與 TRPO 幾何的直接推論。我們 TEMPORAL_TRUST_REGION.md 的命題 4 應**歸功於這條線**,是把 $A=\sum_ta_tH_t$ 拆成逐秒的應用，不是新定理。
- 【推斷,1】把命題 4 推廣到 2-齊次泛函:
  - 設 $D_t(\delta)=\delta^\top H_t\delta$,則 G、$M_p$($p\ge1$)、$\mathrm{CVaR}_k$ 對 δ 都是**凸且 2-齊次**的。
  - 對任何這類泛函 Φ,$\min_\delta -g^\top\delta+c\,\Phi(\delta)$ 的解滿足 $\delta^*(c)=\delta^*(1)/c$(代入 $\delta=u/c$ 即得)。約束形式 $\Phi\le\varepsilon$ 也一樣，只差 $\sqrt\varepsilon$ 的縮放。
  - 所以時間形狀 $p_t$ 由**泛函本身**決定，與預算或係數無關。改用 $M_p$ 或 CVaR,換的是可行集的形狀，因而換了方向;dual 控制器只負責步長。這給了「為什麼要換泛函，而不是調 ε」一個乾淨的理由。
- 【推斷,2】$M_p$ 的有效逐秒權重是 $c_t\propto a_t(D_t/M_p)^{p-1}$。在 $D_t$ 全部相等的點，它與 G 的梯度方向相同。所以 $M_p$ 只有在偏離已經不均勻時才改變方向。在 $\theta=\theta_{ref}$,所有 $\nabla D_t=0$,任何泛函的懲罰梯度都是 0。因此訓練初期，TTR 和全域約束的行為預期幾乎相同。
- 【推斷,3】反過來說，在非平衡點(AdamW、g 隨時間變、有限步數),全域懲罰也可能改變形狀;命題 4 的限制段已記錄實測反例。文獻中沒找到在非平衡動態下比較這兩者的研究【無法查證】。

---

## 5. 反面證據：可能推翻或削弱 TTR 的已知結果

| # | 結果 | 對 TTR 的意涵 | 出處 |
|---|---|---|---|
| R1 | Gao et al. 2022 §3.6、圖 9:KL penalty "does not affect the KL_RL-gold reward frontier",效果 "akin to early stopping";作者也說結果可能對超參數敏感 | 如果在擴散音樂上也成立，品質主要由**偏離量**決定，懲罰形式影響不大。TTR 必須在**相同 G**(或相同 $M_p$)下比較，否則可能只是「偏離變小」的效果 | 【明寫】https://arxiv.org/abs/2210.10760 |
| R1′ | Flow-GRPO §1 宣稱在擴散模型上 KL "not empirically equivalent to early stopping" | 擴散模型上 R1 未必成立，兩邊的證據互相衝突 | 【明寫】https://arxiv.org/abs/2505.05470 |
| R2 | Kwa et al. 2024:reward 誤差為重尾時，存在 proxy reward 任意高但 KL → 0、真實效用卻不比 base 好的策略(Theorem 1、3、Corollary 1);輕尾時 KL 足夠(Theorem 2、4);§6 說這 "is not just a problem of KL" | 任何以偏離**大小**為基礎的約束(包括逐秒的 $M_p$ 或 CVaR)都無法在重尾 RM 誤差下保證不被 hack。TTR 只限制「在哪裡偏離」,不保證「偏離是否有害」 | 【明寫】https://arxiv.org/abs/2407.14503 |
| R3 | Laidlaw et al. 2025(ICLR):Theorem 5.1 用 occupancy measure 的 χ² 給出真實 reward 下界;§5、圖 3:動作分布的小改變可以造成狀態分布的巨大改變;App. A.5 Theorem A.5:一般情況下，動作分布正則無法給出這種下界;表 1、圖 5:χ² 比 KL 好，且對係數更穩健 | **支持**「量測的地方與散度的種類比大小重要」;也**警告**我們:速度場空間的逐秒偏離 $D_t$ 不等於輸出音訊的逐秒改變(latent 的感受野與 decoder 會跨秒混合) | 【明寫】https://arxiv.org/abs/2403.03185 |
| R4 | TRPO §8.1:max-KL 與平均 KL "similar effect",只在 cart-pole 上測過 | 在某些情況下，形狀幾乎不影響結果 | 【明寫】見 §4 |
| R5 | VideoAlign / Flow-DPO §4.2、表 3:沿 timestep 非均勻的 $\beta_t$ 導致 reward hacking,常數 β 比較好 | 非均勻分配 KL 預算可能**有害**;TTR 的逐秒權重若設計不當，也可能把預算推到別處被利用 | 【明寫】https://arxiv.org/abs/2501.13918 |
| R6 | DanceGRPO §2.2:去掉 KL,性能差異很小(沒有消融);DDPO 完全不用 KL | 在部分設定中 reference 正則本身就不重要 | 【明寫】見 §1 |
| R7 | PPO §4:adaptive KL penalty 比 clipping 差;MDPO:不必明確執行 trust region | 懲罰式 trust region 不一定是最好的穩定化手段 | 【明寫】/【摘要】見 §2、§4 |
| R8 | Sparse but Critical §3.2:把約 5–10% 的高偏離 token 換回 base,RL 的收益就消失 | **最強的削弱論點**:集中的偏離可能正是**有用的**改變。A6 的尾段偏離包含「消除尾段靜音與淡出」,這可能是修正，也可能是 hack;TTR 會一併壓掉 | 【明寫】https://arxiv.org/abs/2603.22446 |
| R9 | TRM §7 圖 3:只用 max 或只用平均都失敗，並用才穩定 | 支持「G 加 $M_p$ 或 CVaR」的混合設計，不支持單獨使用峰值約束 | 【明寫】https://arxiv.org/abs/2512.23075 |
| R10 | DFR:速度場 ℓ2 懲罰只間接約束取樣動態;Adjoint Matching(https://arxiv.org/abs/2409.08861)證明 KL 正則微調需要 memoryless noise schedule,否則有 initial value function bias | 速度場 MSE 不等於輸出分布的 KL,逐秒的 $D_t$ 也只是代理量 | 【摘要】 |
| R11(支持) | Qi et al. 2025:KL 集中在前幾個 token 的「淺層 alignment」容易被攻破，加上逐位置約束後比較穩健 | 唯一直接支持「偏離的**分布**影響穩健性」的證據，但領域是 LLM 安全，不是生成品質 | 【明寫】見 §2 |

**有沒有論文直接顯示「限制偏離的形狀對樣本品質沒幫助」,或「reward hacking 與 KL 分布有關而與大小無關」?**
- 前者：沒找到直接以輸出位置形狀為變因、在相同全域偏離下比較品質的研究【無法查證】。最接近的是 TRPO 的 max 對平均(R4,偏中性)與 Flow-DPO 的 β_t(R5,非均勻有害)。
- 後者：沒有論文明說「與大小無關」。Kwa(大小不足以保證)、Laidlaw(量測位置與散度種類重要)、Qi(集中導致脆弱)、Sparse but Critical(集中的改變承載效果)這四篇加起來，構成間接證據。【推斷】這些證據同時支持也削弱 TTR:形狀重要，但被壓掉的集中偏離可能是好的改變。

---

## 6. 對本計畫既有命題的文獻定位(TEMPORAL_TRUST_REGION.md)
| 命題 | 文獻定位 |
|---|---|
| 命題 1(可行集的包含關係、峰值 ≤ T·G) | 冪平均不等式與「平均到 max 的內插」是標準結果(TERM、應力 p-norm 聚合)【推斷:屬教科書層級】 |
| 命題 2($M_q=G(T/S_q)^{1-1/q}$,Rényi 有效支撐) | 冪平均與 Rényi 熵的換算是標準恆等式;沒另外查到把它用在 KL 或偏離預算上的文獻【推斷】 |
| 命題 3(單純的集中度正則不單調) | 沒查到前作【無法查證】;推導屬初等，可以寫成觀察，不宜稱為主要貢獻 |
| 命題 4(全域懲罰只縮放不改形) | 是 TRPO App. C 與 natural gradient 幾何的直接應用(§4),**必須引用**;§4 的 2-齊次推廣是我們的推論 |
| 對數空間 dual 控制器 | 與 Ziegler 2019 §2.2 的 "log-space proportional controller" 一階相同(exp(k·e) 對 1 + k·e);dual ascent 的觀點歸功 RCPO 與 Stooke |

---

## 7. 原創性判斷

### 7.1 可以合理宣稱為新的(以本次檢索為限)
1. **輸出時間位置上的峰值敏感 reference trust region**:在擴散或 flow 模型的 RL 微調中，把 reference 偏離(速度場 MSE)按音訊時間拆成 $D_t$,用 $M_p$ 或 $\mathrm{CVaR}_k$ 這類對每秒單調、凸、單一乘子的泛函當約束;也是 DiffusionNFT 這個本身沒有 reference 項的方法的第一個時間結構化 trust region。所有檢索到的擴散、flow 或音訊方法，對輸出位置不是不做拆分，就是均勻聚合(MORPH)或用固定二值遮罩(Focus-N-Fix)。
2. **音樂 RL 的實證現象**:在 text-to-music 的 RL 微調中，reference 偏離高度集中在結尾 5 秒，且這和特定的 temporal-credit 方法(A6)有關;全域偏離相近的方法(DDPO 對 A6),峰值卻相差約 7 倍。LLM 早有「KL 集中在少數 token」的觀察，所以新的是**音訊擴散上的逐秒版本**與「credit 設計 → 偏離形狀」這條連結，不是集中現象本身。
3. **「形狀由泛函決定、預算只管步長」的 2-齊次表述**,以及「單純集中度正則不單調、不能單獨當 trust region」的觀察。兩者都屬分析層級的小貢獻，宜放在方法動機或附錄，不要當主要貢獻。

### 7.2 必須歸功前作的部分
- 速度場 MSE 當 reference 偏離或 KL 代理:ORW-CFM-W2(Theorem 3、式 (9)(10))、Flow-GRPO 的閉式 KL、CRD 式 (8)、DFR。
- 軌跡 KL 拆成逐步 KL:DPOK Lemma 4.2。
- 對數空間自適應 KL 係數:Ziegler 2019 §2.2;PPO §4;dual ascent 觀點:RCPO、PID Lagrangian。
- max 對平均 KL 的 trust region、逐 state 或逐 token 的 trust region:TRPO §4 與 §8.1、Otto 2021、TROLL、TRM。
- 逐位置非均勻 KL(局部自適應 trust region):Qi et al. 2025 的 β_t、TwDPO(式 (7) 與小節標題)、SparsePO、Se-DPO、KL-Cov(只罰 top-k)。
- 「KL 集中在少數位置」的觀察:Qi 圖 1、URIAL、Sparse but Critical。
- 聚合泛函本身:p-norm 或 KS 的約束聚合(結構最佳化)、TERM、CVaR。
- 「全域預算只改步長」:TRPO App. C 與 natural gradient。
- 輸出區域感知的正則:Focus-N-Fix;音樂樂段 KL 預算:MORPH。

### 7.3 最危險的最接近前作(前 3 名)
1. **MORPH**(Meng,Zenodo 2026-12-02,https://zenodo.org/records/24751671)
   - 重疊:同樣是音樂 flow matching 的 RL、同樣把 reference KL 沿**音樂時間**(樂段)拆開、同樣用 dual 變數維持 trust-region 預算(式 (8)(15)、Theorem 3)。
   - 差異:它的聚合是**均勻**的，明確追求各段受「相同的 trust-region 壓力」;以樂段為單位，不是逐秒;用 SDE Gaussian KL 而不是 forward-process 速度 MSE;dual 是線性投影更新，不在對數空間;沒有冪平均、CVaR 或 max。
   - 風險：審稿人可能說「TTR = MORPH 的 section KL 換一個聚合器」。我們的主張必須落在**聚合器**,以及「均勻聚合允許偏離集中在單一片段」的命題與實測上。
   - 另外，MORPH 的「flow time × musical time 雙軸 credit」也直接碰到我們 temporal credit 主線的原創性，建議另案審查。
   - 它是單一作者、未經同儕審查的預印本，目前只能列為「同期工作」,但必須引用。
2. **Qi et al. 2025(ICLR)與 TwDPO(2026)**:逐位置加權 KL,TwDPO 直接稱為「局部自適應 trust region」。
   - 差異：兩者都在 LLM、離散 token 上，搭配 SFT 或 DPO 目標;權重來自固定的位置排程(Qi)或 attention 重要性(TwDPO),**不是依當下偏離大小的峰值聚合**;沒有單一乘子的 dual 預算控制;都不是擴散模型。
   - 風險：「逐位置加權 KL」的概念不能宣稱為新。
3. **TRPO 的 max-KL 對平均 KL,以及 Trust Region Masking 的 max token KL**:概念上就是 $M_\infty$ 對 $M_1$ 的對立。TRM 還顯示 max 加平均並用最穩定。
   - 差異：拆分的是軌跡上的 state 或 token(MDP 步),不是單一樣本內的輸出時間位置;量的是新舊策略差異(TRM 是 rollout 對訓練策略)，不是對 reference 的偏離;用硬約束或遮罩，沒有中間的 p,也沒有 CVaR。
   - 風險：TRPO 自己發現 max 與平均效果相似(R4)。審稿人可能據此質疑形狀的價值，必須用相同 G 的對照實驗回應。

次要但要引用:Focus-N-Fix(空間遮罩約束)、ORW-CFM-W2(速度場 MSE 正則)、結構最佳化的 p-norm 應力聚合(同一套數學、不同領域)、KL-Cov(只罰 top-k)。

### 7.4 建議的宣稱措辭(草稿)
> 我們把 reference 偏離沿**輸出音訊時間**分解，並以單一乘子、對每秒單調的峰值敏感泛函(冪平均、CVaR)作為 trust region,取代只限制全域平均的做法。逐位置加權 KL(Qi et al. 2025;Huang et al. 2026)、max 與平均 KL 的 trust region(Schulman et al. 2015;Xu et al. 2025),以及約束聚合(p-norm / KS)都是既有工具;我們的貢獻是把它們用在擴散或 flow 模型的 reference 偏離上，並指出全域與均勻分段的預算(含 Meng 2026 的樂段 KL 預算)在可行集上允許偏離集中於單一片段。

---

## 8. 限制與未完成
- 讀到全文段落的有:DiffusionNFT、ORW-CFM-W2、Flow-GRPO、DPOK、DDPO、DanceGRPO、MusicRL、DRaFT、ReFL、Qi et al.、TwDPO、URIAL、KL-Cov、Sparse but Critical、TRM、TRPO、PPO、Ziegler、Gao、Kwa、Laidlaw、RCPO、Stooke、Otto、TempFlow-GRPO、CRD、Focus-N-Fix、Flow-DPO(VideoAlign)、MORPH。其餘標【摘要】者只查到摘要層級。
- **無法查證**:
  - Rockafellar–Uryasev 的定理編號;
  - Kakade 2001 的式號;
  - 結構最佳化原始文獻(KS 1979、Yang & Chen 1996、Duysinx & Sigmund 1998)的內容與章節;
  - CPPO 的 CVaR 隨機變數;
  - QUATRO 是否逐 prompt 執行 KL trust region(摘要沒寫，已從正文排除)。
- 「沒找到峰值敏感的輸出位置 reference 約束」是**負面檢索結果**。檢索沒有涵蓋：中文文獻、2026 年 12 月之後的預印本、各會議的 workshop 論文、程式庫中未發表的實作。
- MORPH 的式 (8) 與式 (15) 之後那段，是從 PDF 抽出的文字閱讀，部分數學符號在抽取時毀損;「均勻壓力」的判讀依據是 App. Theorem 3 之後的明文句子。正式報告引用前，建議人工再核對一次原 PDF。
