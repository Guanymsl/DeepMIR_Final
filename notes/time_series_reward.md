# 時間序列 reward 怎麼拿去 fine-tune(改過的 DDPO)

**現況：已有可重用的 LC 訓練框架；新 RM 的接入和每秒解析度的效果都還沒驗證。**

- **已經有的:** `scripts/ddpo_temporal_train.py` 的 local credit(LC)。它把時間序列 reward 對應到 latent 的時間片段，加進 DDPO 的更新。
- **目前的 reward:** rm_ab 打 5 秒的視窗，每 2.5 秒一個，視窗互相重疊。這個設定下有時間錯位對照的證據(第 4 節)。
- **換成每秒一個分數的 RM 還要做:** 補接口、改參數(第 5 節)，再做端到端測試和效果驗證。這些都還沒做。
- **驗算:** 下面的式子對得上程式；每秒一段的切法和公式也用合成數據驗算過(最後一節)。但這只說明數學和程式一致，不代表接上新 RM 的實驗會成功。

文中的實驗數字是 **2026/12/05 的結果，主實驗各 5 個 seed**(打亂對照 SH 和 β=0.02 的 DDPO 是 3 個 seed)。練更久(3 個 seed)和 λ 掃描(1 個 seed)也已跑完，結果在第 4 節。

**一句話摘要(可以直接轉給 RM 那邊):** 我們已實作 LC 方法，把時間序列 reward 對應到 latent 的時間片段、加進 DDPO 的更新，並在現有的視窗 reward 上有時間錯位對照的證據。接上每秒 RM 的路徑很明確，但接口、端到端測試和效果驗證都還要做。

## 記號

| 符號 | 意思 | 我們的設定 |
|---|---|---|
| $c$ | 一個 text prompt | MusicCaps |
| $g=1..G$ | 同一個 prompt 生成的 $G$ 個樣本 | $G=8$ |
| $t=1..N$ | SDE 取樣步 | $N=20$ |
| $x_t\in\mathbb R^{T\times C}$ | 第 $t$ 步的 latent | 10 s:$T=250$(每秒 25 frame),$C=64$ |
| $k=1..K$ | 時間片段，每秒一段時第 $k$ 段 = 第 $[k-1,k)$ 秒 | 每秒一段：$K=10$;目前：$K=4$(每段 2.5 s) |
| $\mathcal F_k$ | 第 $k$ 段的 latent frame | 每秒一段：25 個；目前：62–63 個 |
| $r_{g,k}$ | 樣本 $g$ 第 $k$ 段的 reward(時間序列) | |
| $R_g$ | 樣本 $g$ 的整段 reward | 見第 1 節 |

每一步取樣是高斯 policy(跟 Flow-GRPO 一樣，用保持邊際分布的 SDE):
$\pi_\theta(x_{t-1}\mid x_t,c)=\mathcal N\big(\mu_\theta(x_t,t,c),\,\sigma_t^2 I\big)$。

每個 latent frame 的 log-likelihood(對 channel 取平均):

$$\ell^{g}_{t,f}(\theta)=\frac1C\sum_{j=1}^{C}\log\mathcal N\big(x^{g}_{t-1,f,j};\ \mu_\theta(x^g_t,t,c)_{f,j},\ \sigma_t^2\big)$$

## 1. 從 reward 序列算 advantage

**整段 reward $R_g$ 目前的程式只允許兩種選擇**(檢查在 `ddpo_temporal_train.py` 第 180 行):
- 同一個 RM 對整段打分。目前的主實驗是 rm_ab 打整段 10 s,視窗也是 rm_ab 打。
- 序列的平均 $R_g=\frac1K\sum_k r_{g,k}$,參數 `--reward temporal`。

這是**程式的設計選擇，不是數學上的必要條件**。我們這樣設計，是希望 local 項分配的就是組成整段 advantage 的同一個 reward,這樣第 3 節的特例才有「同一秒互相比」的解釋。數學上，用「另一個 RM 打整段」配「新 RM 打每秒」也可以，只是要改這個檢查，那個解釋也不再成立。

**整段的 advantage**(就是原本的 DDPO,同 prompt 的 $G$ 個樣本內標準化):

$$A_g=\mathrm{clip}\Big(\frac{R_g-\bar R}{s_R+10^{-4}},\ \pm c_A\Big),\qquad \bar R=\frac1G\sum_{g}R_g,\quad s_R=\mathrm{std}_g(R_g)\ \text{(樣本標準差)}$$

**每段的 local advantage**(兩次置中):

$$\tilde r_{g,k}=r_{g,k}-\frac1K\sum_{k'}r_{g,k'}\qquad\text{(拿掉這個樣本自己的整體水準，那是 }A_g\text{ 的事)}$$

$$d_{g,k}=\tilde r_{g,k}-\frac1G\sum_{g'}\tilde r_{g',k}\qquad\text{(拿掉所有樣本在同一段共有的起伏，見第 3 節)}$$

$$a_{g,k}=\mathrm{clip}\Big(\frac{d_{g,k}}{s_R+10^{-4}},\ \pm c_A\Big)$$

分母跟 $A_g$ 一樣，是**整段 reward 的跨樣本標準差**,不是每一段各自的標準差。clip 有作用時，再把兩種平均重新扣回 0;沒有 clip 到時，這一步不會改變任何值。

**Cover 怎麼設：看分數「評的是哪段時間」,不是模型「看了多少」。**
- RM 可以讀整段音樂(節奏、和聲本來就需要上下文),再輸出第 $k$ 秒的分數。只要這個分數評的是第 $k$ 秒的品質，就是每秒一段、Cover 為單位矩陣。
- 如果每個分數評的是比一段還長的區間(例如目前用 rm_ab 評 5 s 視窗、每 2.5 s 一段),就先把分數平均分給它蓋到的片段，再扣掉每個樣本按 frame 加權的平均:

$$a=d\,\mathrm{Cover}^{\mathsf T}$$

**前提是分數是局部的品質。** 如果第 $k$ 個分數是累積分數(前 $k$ 秒的總評)或 prefix value(從前 $k$ 秒預測整首的好壞),就不能照這裡的方式直接用，例如可能要先取相鄰兩秒的差，需要另外設計。

## 2. Loss

每段的 log-prob 和 ratio:

$$L^g_{t,k}(\theta)=\frac1{|\mathcal F_k|}\sum_{f\in\mathcal F_k}\ell^g_{t,f}(\theta),\qquad \rho^g_{t,k}=\exp\big(L^g_{t,k}(\theta)-L^g_{t,k}(\theta_{\text{old}})\big)$$

整段的 ratio $\rho^g_t$ 一樣，只是對全部 $T$ 個 frame 取平均。

$$\mathcal L(\theta)=\frac1{GN}\sum_{g,t}\Big[\underbrace{\max\big(-A_g\rho^g_t,\ -A_g\,\mathrm{clip}(\rho^g_t,1\pm\epsilon)\big)}_{\text{原本的 DDPO-clip}}\ -\ \lambda\,m^g_t\sum_{k}\frac{|\mathcal F_k|}{T}\,a_{g,k}\,\rho^g_{t,k}\Big]+\beta\,\mathrm{KL}$$

- **$m^g_t\in\{0,1\}$:** PPO 把整段那一項 clip 掉時是 0,也就是 $A>0$ 且 $\rho>1+\epsilon$,或 $A<0$ 且 $\rho<1-\epsilon$。$m$ 當常數，不算梯度。
  - 所以每個樣本只有一個 trust region,就是 DDPO 原本那個。
  - PPO 擋下某個樣本的某一步時，那一步的 **reward 梯度**(整段項和 local 項)都停掉，但 **KL 的梯度仍然存在**。
- **KL:** $\mathrm{KL}=\frac1{GN}\sum_{g,t}\frac{\mathrm{mean}_{f,j}\,(\mu_\theta-\mu_{\text{ref}})^2}{2\sigma_t^2}$,ref 是關掉 LoRA 的 base model。
- **我們的設定:** $\epsilon=10^{-4}$、$c_A=5$、$\beta=0.04$、$\lambda=1$。

## 3. 梯度長什麼樣子(直觀)

在 $\theta=\theta_{\text{old}}$($\rho=1$、$m=1$)時，完整的梯度是:

$$\nabla_\theta\mathcal L=-\frac1{GN}\sum_{g,t}\frac1T\sum_{f=1}^{T}\big(A_g+\lambda\,a_{g,k(f)}\big)\,\nabla_\theta\ell^g_{t,f}\ +\ \beta\,\nabla_\theta\mathrm{KL}$$

**reward 部分**:每個 latent frame 拿到的 advantage = 整段的 $A_g$ + 它所在那一段的 $\lambda a_{g,k}$。$\lambda=0$ 就是原本的 DDPO,每個 frame 都拿同一個 $A_g$。

**「同一秒互相比」只在特例成立。** 條件要全部成立:
1. $\lambda=1$;
2. $R_g$ 是序列平均(`--reward temporal`);
3. Cover 是單位矩陣;
4. 每段一樣長;
5. advantage 沒被 clip。

這時

$$A_g+a_{g,k}=\frac{r_{g,k}-\frac1G\sum_{g'}r_{g',k}}{s_R+10^{-4}}$$

意思是：每個樣本的第 $k$ 秒，只跟同一個 prompt 其他樣本的第 $k$ 秒比，但分母仍是整段 reward 的標準差 $s_R$。**目前的主實驗不是這個特例**:整段 reward 是 rm_ab 打整段，不是視窗平均；視窗也互相重疊。

另外兩個性質(都是對 credit 而言，不是對梯度):
- **$\sum_k|\mathcal F_k|\,a_{g,k}=0$:** local credit 在 clip 內按 frame 加權的總和為 0,不改變這個樣本整體的平均 advantage。這**不代表** local 項對參數的梯度為 0,因為不同 frame 的 $\nabla_\theta\ell$ 不一樣，加權後一般不會抵消。
- **$\sum_g a_{g,k}=0$:** 所有樣本在同一段共有的起伏，不算任何人的功勞。

**為什麼要第二次置中：這是設計時的假說，目前沒有證實。**
- 假說：共有的起伏對單一樣本來說不是可以改進的訊號，留著只會增加變異，而且可能更快碰到 clip 上限。
- 理論上，扣掉同一段的 group 平均很像 policy gradient 的 baseline,主要影響變異，不改變期望的更新方向。但這忽略了樣本自己也算在平均裡的 $1/G$ 項，以及 clip 的影響。
- 實驗上，不做這一步的 CC 在 rm_ab 上跟 LC 差不多(第 4 節),沒有顯示這一步必然有益。
- 共有的起伏也可能是真實的音樂結構，例如前奏通常比較平淡。

所以要不要做第二次置中，換了新 RM 之後要重新用實驗決定。

## 4. 實驗上的證據，以及它能說明的範圍(2026/12/05,主實驗 5 個 seed)

以下都是 10 s、rm_ab 打 5 s 視窗、訓練 60 epoch 的結果(詳見 `notes/lc_report.md` 的第四、五階段)。DDPO、LC、TP、BC、CC 各 5 個 seed,SH 3 個 seed。評分用的也是 rm_ab,就是訓練用的那個 reward。p 值是以 run 為單位(同 seed 配對)的 t 檢定，下面 6 個比較一起做了 Holm 多重比較校正。

| 組別 | 做法 | rm_ab 相對 base |
|---|---|---|
| DDPO | 標準 DDPO | +0.052 |
| LC | 本方法,λ=1 | +0.115 |
| SH(打亂對照) | local credit 換給同一個 prompt 的另一個樣本(3 個 seed) | +0.039 |
| TP(時間錯位對照) | 保留自己的 local credit,但打亂片段的時間順序 | +0.037 |
| BC(視窗平均對照) | 不用 local credit,整段 reward 改成視窗分數的平均 | +0.060 |
| CC(只在 clip 內置中) | 拿掉第二次置中 | +0.104 |

以 run 為單位的檢定(括號內是 Holm 校正後的 p):

- LC − DDPO:平均 +0.063，5 個 seed 都是正的(p ≈ 0.038)。
- LC − TP:平均 +0.078，5 個 seed 都是正的(p ≈ 0.023)。
- LC − BC:平均 +0.055，5 個 seed 都是正的(p ≈ 0.047)。
- CC − DDPO:平均 +0.052，5 個 seed 都是正的(p ≈ 0.038)。
- LC − CC:平均 +0.011，4 個 seed 是正的(p ≈ 0.43)。
- LC − SH:平均 +0.071，3 個 seed 都是正的(p ≈ 0.084)。

校正後的 p 都接近 0.05，5 個 seed 的檢定力仍然有限。CC 在 rm_ab 上跟 LC 分不出高下，所以換了新 RM 之後，有沒有第二次置中兩種都值得跑。

**這些證據支持的是:** 在目前 5 s 視窗、訓練 60 epoch 的設定下,credit 的時間對應有幫助。

**練更久(120 epoch,seed 0–2):** LC 平均 +0.202,同樣練 120 epoch 的標準 DDPO +0.127。3 個 seed 都是 LC 較高(差 +0.030 / +0.124 / +0.071,p ≈ 0.11,未校正)。同樣這 3 個 seed 在 60 epoch 時差距平均 +0.066,練更久之後沒有縮小。

**λ 掃描(seed 2,60 epoch,每個 λ 只有 1 個 seed):** 標準 DDPO +0.038,λ=0.5 +0.065,λ=1 +0.108,λ=2 +0.119。從 0.5 到 1 明顯上升,1 到 2 差不多，但 λ=2 比 λ=1 大聲 0.34 dB。所以 λ=1 不是剛好挑到的高點。

**它沒有證明的:**
- 每秒一個分數的 reward 有效；
- 分數對應到人耳聽到的好壞(還沒有真人聽測);
- 練更久之後 LC 一定比較好。120 epoch 的比較只有 3 個 seed,p ≈ 0.11,只能說方向一致。

## 5. 接上每秒一個分數的 RM 要做的事

1. **接口。** `reward_interface.py` 現在是把音樂切成視窗、每個視窗各打一次分。每秒分數的 RM 如果是整段輸入、一次輸出 10 個數，就要加一條「整段進、序列出」的路徑，回傳 shape 為 (clip 數, K) 的陣列。要寫多少，要等 RM 的輸入輸出格式確定才知道。
2. **參數。** 照第 1 節的規則，整段 reward 用序列平均時要加 `--reward temporal`。只改時間參數會被第 180 行的檢查擋下:

   ```
   --reward temporal --temporal-reward <新 RM> --duration 10 --local-win 1 --local-hop 1 --local-lambda 1
   ```

   這樣是 $K=10$、Cover = 單位矩陣、每段 25 frame。前提是第 $k$ 個分數評的是第 $k$ 秒的局部品質(模型本身可以看整段)。如果分數評的是更長的區間，視窗要照那個區間設定，可能也要改切段的程式；如果是累積分數或 prefix value,要另外設計(第 1 節)。
3. **管線 sanity check。** 先用不需要模型的合成 reward `rms_split`,在 1 s 解析度跑一次：把上面指令的 `<新 RM>` 換成 `rms_split`。
4. **端到端測試和效果驗證。** 接上真的 RM 先跑短的確認能動，再跑完整的比較，至少要有：
   - 跟 DDPO 比；
   - 1 s 版的時間錯位對照(TP);
   - 1 s 版的 λ 掃描。5 s 設定的 λ 掃描只能當起點，不能直接決定新設定的最佳 λ。
5. **延長到 30 s。** 取樣、打分和反傳的計算量約變 3 倍($T=750$、$K=30$),可能要把 group 或每個 epoch 的 prompt 數調小。

**要跟 RM 那邊確認的:**
- **輸出語意:** 第 $k$ 個分數是第 $k$ 秒本身的局部品質，還是累積分數(前 $k$ 秒的總評)或 prefix value(從前 $k$ 秒預測整首)?後兩種不能直接用(第 1 節)。
- **時間對齊:** 第 $k$ 個分數評的是哪一段時間？是 $[k-1,k)$ 秒，還是以第 $k$ 秒為中心的更長區間？模型讀多少上下文都可以，我們需要知道的是分數評的區間。
- **人耳一致性:** 每秒的分數跟人耳感受的一致程度，有沒有驗證過，或打算怎麼驗證(例如人工標註的每秒好壞)?原生每秒輸出只解決「拿整段 RM 評短窗」的分布不匹配，不保證每秒的分數是準的。
- **輸入格式:** 取樣率、單聲道還是立體聲、需不需要 text prompt。
- **分數本身:** 有沒有另外輸出整段的分數？分數越高越好嗎？不同位置的分數能不能直接比(有沒有系統性的位置偏差)?
- **速度:** 每個 epoch 要打 64 段(8 個 prompt × 8 個樣本),最好每批幾秒內打完，才不會拖慢訓練。

**拼接測試(建議，檢查局部敏感性):** 拿一段 RM 給高分的音樂，把第 $k$ 秒換成一段明顯差的音訊(例如雜訊，或另一首低分音樂的片段),看分數怎麼變。換不同的 $k$ 多試幾次。
- 預期第 $k$ 秒下降最多。
- 相鄰幾秒也下降是合理的，例如轉接突兀或節奏被打斷。所以不要求其他秒完全不變，而是看下降幅度怎麼隨著跟第 $k$ 秒的距離變小。
- 這個測試只檢查「分數對局部變化敏不敏感、時間有沒有對齊」,**不能驗證人耳一致性**。人耳一致性要另外驗證。

## 6. 限制

- **代理目標:** DiT 的 attention 會混合所有 frame,所以推第 3 秒的 frame 也會影響其他秒的輸出。每段的 ratio $\rho_{t,k}$ 是我們設計的代理目標，不是 DDPO 原本的 trajectory ratio。它的效果只在 5 s 視窗的設定下用 TP 對照從實驗上支持過，沒有理論保證。
- **每段 frame 變少:** 每秒一段時每段只有 25 個 frame,現在是 62–63 個，每段的估計會比較吵，最佳 λ 可能不同。
- **雜訊會被放大:** RM 每秒的分數如果很吵,local credit 會把雜訊一起放大，放大倍數就是 λ。

## 驗證(只驗證數學和程式一致)

**單元測試:** `scripts/test_credit_assignment.py` 測了 Cover、兩次置中、第 3 節特例的等式，以及 reward 部分的梯度公式(含 PPO 擋下的情況)。

**每秒一段的合成驗算:** 設定是 10 s、1 s 視窗、1 s hop、$T=250$、8 個樣本，reward 是刻意加入位置效應的隨機數，條件是第 3 節的特例。以下全部成立:
- $K=10$、Cover = 單位矩陣、每段 25 frame;
- $A_g+a_{g,k}=(r_{g,k}-\text{同秒的 group 平均})/(s_R+10^{-4})$;
- 每個樣本按 frame 加權的 credit 總和為 0,每一秒的 group 總和也為 0;
- 不含 KL 時，每個 latent 元素的梯度剛好是 $-(A_g+a_{g,k(f)})/(GTC)$。

**沒有驗證的:** 新 RM 的接口(還不存在)、1 s 設定的端到端訓練，以及任何效果。
