# 改用 Temporal DiffusionNFT(2026-12-10)

**現況:主線從 DDPO／LC-DDPO 改成 DiffusionNFT,並把每秒 reward 變成逐 frame 的權重。實作和正確性檢查都做完了；短程 pilot 還沒看到 RM 分數改善;消融和 3 個 seed 的正式比較正在跑。**

- **為什麼換：** NFT 不需要 log-prob,可以直接用 ACE-Step 原本的 ODE 取樣。它的 loss 本來就是逐 frame 平均，每秒 reward 可以直接變成逐 frame 權重(第 1 節)。
- **已驗證：** 權重在時間上是常數時，時間版本和 Standard NFT 的 loss、梯度、AdamW 更新完全一致，所以時間版本是 Standard NFT 的推廣(第 4 節)。
- **目前結果：** 40 次更新、10 個驗證 caption 的 pilot 裡，三個方法相對原版的 RM 分數差都在 −0.002 到 −0.005,**沒有改善**(第 4 節)。
- **接下來最優先：**
  1. 驗證 RM 的每秒分數有沒有對準時間位置。用現成音檔就能做，不用重訓。
  2. 做真人盲聽。
  3. 之後要不要再花 GPU,看正式結果決定(第 5 節)。
- **目前沒有任何「音樂品質變好」的結論。** RM 分數不等於人耳判斷。

> 這份的數字和 [lc_report.md](lc_report.md) **不能直接比**:兩邊的 RM、取樣器、長度和 group size 都不同。正式比較會在新設定下重跑 DDPO 和 LC-DDPO(第 3 節的 A1、A2)。

---

## 1. 為什麼從 DDPO 換成 DiffusionNFT

| | DDPO／LC-DDPO(repo 現有) | DiffusionNFT(新主線) |
|---|---|---|
| 需要什麼 | 每一步的 log-prob,所以要把 ODE 取樣改成 SDE | 不需要 likelihood;用乾淨 latent 做 forward noising 算 loss |
| 訓練時的取樣器 | SDE(和 ACE-Step 原本的 ODE 不同) | 原本的 ODE,和推論一樣 |
| 時間局部 credit 放在哪 | 加到 advantage 上，乘進每段的 log-prob ratio | 直接當正／負 implicit policy 的逐 frame 混合權重 $w_f$ |

NFT 的正式設定照原論文用 CFG-free(guidance = 1),所以取樣和訓練用的 velocity 一致。

另一個動機(**還沒驗證**):隊友 GCCA 實驗的試聽裡，用隨機 SDE 取樣器(noise 0.7)生成的原版就已經很難聽，可能是取樣器造成的。NFT 用原本的 ODE 取樣，可以避開這個問題。

參考：DiffusionNFT 原論文 arXiv 2509.16117;官方程式 NVlabs/DiffusionNFT(commit `cbb14f8`)。

## 2. 設定

| 項目 | 設定 |
|---|---|
| 生成模型 | ACE-Step 1.5 SFT + LoRA |
| 長度 | 30 秒;latent 為 $[1, 750, 64]$,每秒 25 個 frame |
| Group size | $G = 4$(同一個 prompt 生 4 首) |
| RM | AIME 資料集的 Music Quality 標籤;凍結 MERT + 簡單 MLP;測試集偏好準確率 0.699 |
| Reward 解析度 | 1 Hz,每首 30 個分數，一個 prompt 得到 $4 \times 30$ 的矩陣 |
| Prompt | MusicCaps;held-out 300 題 |
| 訓練 timestep | 生成用 50 步；每首從這 50 個 timestep 抽 4 個做 forward noising |
| Old policy | 每完成一個 group 的更新，用官方 type-1 decay $\min(0.001\cdot\text{step},\,0.5)$ |
| Seed | 開發用 42;正式用 42／43／44(週末加 45／46) |

**RM 的限制：** 每個「每秒分數」其實是以該秒為中心、5 秒視窗的 MERT pooling,而且 RM 是用整段偏好標籤訓練的。所以 1 Hz 輸出**不是**每秒各自獨立的判斷，也還沒證明能準確定位局部品質。第 5 節的定位驗證就是要檢查這件事。

## 3. 方法

### 3.1 Standard DiffusionNFT

記號:$t=1$ 是噪聲端,$t=0$ 是資料端。

$$x_t = (1-t)\,x_0 + t\,\varepsilon,\qquad v = \varepsilon - x_0,\qquad \hat x_0 = x_t - t\,v$$

令 current policy 為 $v_\theta$,old policy 為 $v_{\text{old}}$,pretrained reference 為 $v_{\text{ref}}$,$\text{sg}$ 為 stop-gradient:

$$v^+ = \beta\,v_\theta + (1-\beta)\,\text{sg}(v_{\text{old}}),\qquad v^- = (1+\beta)\,\text{sg}(v_{\text{old}}) - \beta\,v_\theta$$

$$x^\pm = x_t - t\,v^\pm,\qquad d^\pm = \text{sg}\Big(\max\big(\overline{|x^\pm - x_0|},\ 10^{-5}\big)\Big)$$

其中 $\overline{\,\cdot\,}$ 是對有效 frame 和 channel 取平均。每個 frame $f$ 的 loss:

$$\ell^\pm_f = \frac{\text{mean}_c\,(x^\pm_f - x_{0,f})^2}{d^\pm}$$

$$L = \frac{a}{\beta}\ \text{mean}_{\text{樣本},\,f}\Big[w_f\,\ell^+_f + (1-w_f)\,\ell^-_f\Big] + c_{\text{ref}}\ \text{mean}\,(v_\theta - v_{\text{ref}})^2$$

- $a$ 是 advantage 的截斷上限。
- $\beta$ 是 implicit mixture 的比例，和 $c_{\text{ref}}$ 是兩個不同的參數。
- Reference 項是 velocity 的 MSE,不能直接稱為 KL。
- **Standard NFT** 讓整首共用同一個 $w$;**時間版本**保留同一個全曲的 $d^\pm$,只讓 $w_f$ 隨 frame 變。

### 3.2 整段 credit(group-relative)

第 $g$ 首的第 $k$ 秒 reward 為 $r_{gk}$,整段分數 $R_g = \text{mean}_k\, r_{gk}$:

$$A_g = \frac{R_g - \text{mean}_{g'} R_{g'}}{\sigma_g},\quad \sigma_g = \text{std}_{g'}(R_{g'}) + 10^{-4},\qquad w_g = \text{clip}\Big(0.5 + \frac{\text{clip}(A_g, -a, a)}{2a},\ 0,\ 1\Big)$$

### 3.3 時間局部 credit

先算 $A_{gk} = A_g + \lambda\,\ell_{gk}$,再映射成候選權重 $\tilde w_{gk} = 0.5 + A_{gk}/(2a)$。每秒的權重再展開到該秒的 25 個 frame。各方法的差別在局部項 $\ell_{gk}$:

| 方法 | 局部項 $\ell_{gk}$ |
|---|---|
| Standard | $0$ |
| Clip-centered | $(r_{gk} - R_g)/\sigma_g$:扣掉自己整首的平均 |
| Group-centered | $(r_{gk} - \text{mean}_{g'} r_{g'k})/\sigma_g$:扣掉同一秒、同組其他首的平均 |
| Direct additive(未置中對照) | $(r_{gk} - \text{mean}_{g'} R_{g'})/\sigma_g$:不置中，會改變整段的貢獻 |
| Double-centered | 先做 clip 置中，再扣同一秒的跨樣本平均，最後把每首的局部平均恢復成 0 |
| Global-preserving(主方法) | 局部項和 clip-centered 相同，但最後一步把 clip 換成投影 |

**投影(global-preserving):**

$$\min_{w}\ \sum_k q_k\,(w_k - \tilde w_k)^2\quad \text{s.t.}\quad 0 \le w_k \le 1,\quad \sum_k q_k\,w_k = w_g$$

KKT 解為 $w_k = \text{clip}(\tilde w_k - \tau,\ 0,\ 1)$,$\tau$ 用 fp64 二分法求，沒有有效 frame 的位置排除。這樣能保證每首的平均權重等於整段權重 $w_g$。但**平均保留不代表梯度保留**,保留平均有沒有額外價值要靠實驗回答。

**可識別性發現：** 原本的 `direct`(直接用每秒的 group-relative reward)在長度相同、全部有效、共用分母時，和 double-centered 代數上等價，實測權重差約 $1.2\times10^{-7}$。所以兩者不能當兩個獨立方法，另外新增上表的 direct additive 當未置中對照。

## 4. 實驗與目前結果

### 4.1 正確性檢查(全部通過)

- 固定 seed 的 ODE 取樣重跑兩次，latent 和音訊的最大差都是 0。
- 權重在時間上是常數時，時間版本和 Standard NFT 的 loss、梯度、AdamW 更新完全一致(真實 LoRA 一次更新的 L2 約 0.01508)。
- RM 接上 30 秒輸入，輸出 30 個有效分數。
  - 一首測試音檔的整段分數 $R \approx 0.413$;全靜音約 $-4.14$;把第 11 秒遮掉後約 $0.311$。
  - 這只是單首 sanity check,不代表 RM 能定位。
- 部署前 27 項測試通過(數學、投影、RM 介面、時間對齊、定位與 reward noise 等)。

### 4.2 Synthetic(toy,不代表音質)

- **解析 Gaussian flow**(400 次更新，3 個 seed)的目標誤差：
  - Standard 0.046–0.080
  - 正確時間權重 0.0055–0.0084
  - 投影 0.0046–0.0085
  - 時間打亂 0.47–0.62
- 也就是說，在 reward 真的有時間結構時，時間權重能學到，打亂就學不到。
- **ACE-Step 上的 RMS 目標**(12 次更新，4 個 prompt)的配對差：
  - Standard +0.0055
  - Clip-centered +0.0066
  - 投影 +0.0017
  - 打亂 −0.0014
- 這組幅度很小、只有單 seed,而且不同組跑在不同型號的 GPU 上，所以不比較方法優劣。

### 4.3 AIME pilot(40 次更新，單 seed,10 個驗證 caption,同一張 GPU)

和原版同題、同 seed 的推論配對比較:

| 方法 | Δ RM 整段 | Δ 最差 10% 秒 | Δ CLAP(中段) |
|---|---:|---:|---:|
| Standard NFT | −0.00210 | −0.00599 | −0.00278 |
| Global-preserving Temporal NFT | −0.00526 | −0.00517 | −0.00303 |
| Direct additive | −0.00347 | −0.01033 | −0.00409 |

三組都沒有看到改善。40 次更新(160 首)的預算很小，正式比較會用 640 首和 3 個 seed。

### 4.4 正在跑的實驗

- **消融：** 每組 160 首等預算，單 seed,共 38 個 run(33 個設定加 5 個同硬體的重複基準)。
  - **時間錯位對照**(B):時間打亂、同組換樣本、隨機零均值 credit、時間反轉、時間平移。
  - **解析度**(C):30／15／10／6／5／3／2／1 秒，都由同一組 1 Hz 分數聚合。
  - **$\lambda$**(D):0／0.25／0.5／1／2／4。
  - **其他**(E–H):正規化與映射(E)、平滑與多尺度(F),以及 group size 2／4／8／16(G,固定總樣本數，更新次數分別為 80／40／20／10)和 $c_{\text{ref}}$ 0／0.001／0.01(H)。
- **正式比較：** 8 個方法 × 3 個 seed = 24 個 run,每個 run 訓練 640 首。另以原版 A0 當推論參照。

| ID | 方法 |
|---|---|
| A0 | 原版 ACE-Step 1.5 |
| A1 | Standard DDPO(在新設定下重跑) |
| A2 | Local Credit DDPO(在新設定下重跑) |
| A3 | Standard DiffusionNFT |
| A4 | Direct additive Temporal NFT |
| A5 | Clip-centered Temporal NFT |
| A6 | Double-centered Temporal NFT |
| A7 | Global-preserving Temporal NFT(主方法) |
| B1 | A7 + 時間打亂(主要錯位對照) |

- **評估：**
  - 300 題 held-out MusicCaps,用 RM、最差 10% 秒、CLAP、Audiobox 打分，再做同題同 seed 的配對統計。
  - 另外 15／45 秒各 40 題，按風格和「有沒有提到人聲」分層。
  - 主要比較是 **A7 vs A3**(時間權重有沒有用)和 **A7 vs B1**(位置要不要對)。
- **公平性：**
  - 同一個 seed 的所有方法跑在同一張 GPU 上，可以配對比較。
  - DDPO 每批做 2 次 PPO 更新,NFT 做 1 次。生成樣本數、optimizer 更新次數和 GPU 時間分開報告。

## 5. 接下來(12/10 討論的想法)

### 5.1 RM 時間定位驗證(最優先，不用重訓)

**為什麼最優先：** 方法的前提是 RM 的每秒分數能指出「哪裡不好」。但每個分數看的是約 5 秒視窗，訓練標籤也是整段偏好。如果定位不準，再多訓練也回答不了「位置放對有沒有用」。

**作法：**
- 音檔：拿 120 首現成的 30 秒音檔(先前專案的原版、DDPO、LC 各 40 首,40 個 caption)。
- 擾動：在已知位置加入 9 種局部擾動(例如節拍錯位、破音、雜訊),另設 3 種對照。
- 擾動的長度(0.5–5 秒)、位置和強度都按事先固定的配額抽樣。
- 重抽樣時以 caption 為單位分群。

**通過條件**(主要看 1–3 秒的人工擾動，事先固定):
1. 完成超過 100 首。
2. 擾動區內的分數下降大於區外，差值的 95% CI 下界大於 0。
3. Hit@3 比機會值高至少 15 個百分點，扣掉機會值後的 CI 下界大於 0。

另外分開報告：對照組的誤報率，以及自然淡出和安靜段落會不會被誤判成「差段」。

注意：人工擾動測得到，不等於 RM 能定位一般的審美好壞。

### 5.2 真人盲聽

- 主要比較：**Temporal NFT vs Standard NFT**。次要比較：**Temporal NFT vs 時間打亂**。
- 用同題、同生成 seed 的配對音檔，分開問兩個問題：
  1. 哪首整體比較好?
  2. 哪首的差段比較少?
- 素材規劃：
  - 4 組對照，各 48 對，依 caption 有沒有提到人聲分層，橫跨 3 個 seed。
  - 做成 24 份、每份 16 題的清單。
  - 受試者拿到的檔案和答案分開放。
- 要實際招募並收到回答，才會有人耳結果。

### 5.3 GPU 預算怎麼花：看正式結果決定

| 正式結果 | 下一步 |
|---|---|
| Temporal NFT 穩定贏 Standard 和時間打亂 | 等新版 RM 到了，用它重跑這三組，測方法能不能跨 RM |
| 三組接近，但定位驗證通過 | 只加一個診斷：固定生成樣本數，把每首用於 NFT loss 的 timestep 從 4 增到 16,看差異是不是被訓練預算壓住 |
| 定位驗證沒過 | 先處理 reward 訊號，不加訓練輪數 |

### 5.4 週末延長(12/10–12/13,門檻都事先固定)

| 項目 | 作法與判定 |
|---|---|
| 640 → 2,560 首 | 從正式的 640 首 checkpoint 接續(optimizer、old policy、RNG 和 prompt 順序都接著用)。定位通過才跑 A3／A7／B1;沒通過的話，只留 Standard NFT 收斂診斷和 synthetic 對照 |
| 5,120／10,240 首 | 只看固定的 24 個開發 caption。延長到 5,120 首要同時滿足兩點：(1) A7 在最差 10% 秒上贏 A3 和 B1 各至少 +0.02,或 A7 的 RM 隨預算再升至少 +0.02;(2) CLAP(中段)和原版的差不低於 −0.01。10,240 首要再有訊號，而且剩餘時間夠三組都跑完 |
| 5 個 seed | 新增 seed 45／46,跑 A3／A7／B1,先確認 640 首預算下的配對差 |
| 4 vs 16 timestep | 生成維持 50 步。比較 640 首等樣本的 checkpoint,另存「訓練時間追平 4-timestep 版本」時的 checkpoint,報告實測時間差 |
| 最佳化診斷 | Standard 仍弱時，才掃學習率 ×0.25／0.5／2;hard old-policy 更新、8 timestep 依結果條件加做 |
| Reward noise | 先離線比較：加噪、遮掉部分秒數、±1／2／3／5 秒錯位、平滑。這些操作都保留整段平均，再量權重偏差、投影誤差、局部幅度與飽和。定位通過才跑加噪下的整段 vs 投影訓練 |

訓練在 12/13 18:00(台灣時間)截止，評估到 20:00,彙整目標 22:00。

### 5.5 跨 RM

等負責 RM 的組員做出新版 RM 再做。在那之前，基本 RM 的主線不等它。

## 6. 和 repo 現有內容的關係

- [lc_report.md](lc_report.md) 的 LC-DDPO 結果仍然有效，但它是舊設定(rm_ab 打 5 秒視窗、10 秒 clip、SDE 取樣、$G=8$),和這份的數字不能混在一起比。
- Temporal NFT 的程式在 [`temporal_nft/`](../temporal_nft/README.md)。CPU 測試可以直接跑(定位的 2 項要先設 `GCCA_ROOT`),但訓練和評估要用到 GCCA 實驗的生成、RM 和評估程式，那部分還不在 repo 裡。
- Held-out 評估、週末評估和盲聽素材的程式要等盲聽收集結束才放上來，因為它們定義了測試音檔的生成 seed。
- 12/10–12/11 的正式結果、週末長訓練、全部數學推導(含隊友的稽核與建議)和到週一的排程，整理在 [temporal_nft_report_2026-12-11.md](temporal_nft_report_2026-12-11.md)(同名 PDF)。之後的結果也會寫成新的報告。
- 12/12 的結果(7 個 seed 的正式比較、A6 只在結尾得分且不收尾、獨立品質評估 Audiobox 判 A6 較差、R2 強基線兩臂都不穩定、A8 pilot)整理在 [temporal_nft_report_2026-12-12.md](temporal_nft_report_2026-12-12.md)(同名 PDF)。
