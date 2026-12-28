# METHODS:方法與數學(累積里程碑,2026-12-15)

> 這份文件整理本專案到 2026-12-15 為止用過、提出過或否決過的全部方法與數學。每一項都寫出:原始問題、公式、實作位置、與前一代的差異、假設、真實實驗結果(含絕對數字、CI 與來源)、失敗原因或限制,以及是否值得繼續。
>
> 寫法原則:**公式以程式為準**(讀過 `temporal_nft/tnft/credit.py`、`objective.py`、`ddpo.py`、`temporal_nft/scripts/train.py`、`scripts/ddpo_train.py`、`scripts/credit_assignment.py` 與時間信任域包裝程式);來源沒有的東西寫「資料不足」或「本專案未探索」,不補猜。

## 讀法

### 證據標籤

每個主張後面都有一個標籤:

| 標籤 | 意義 |
|---|---|
| 【已證明(數學)】 | 有完整證明,或是程式中的精確恆等式(通常另有數值核對)。成立範圍限於所寫的假設。 |
| 【理論假說】 | 推論、模型預測或解釋,沒有直接實驗支持;或只有相關、沒有因果。 |
| 【TOY 模擬】 | 合成環境、Monte Carlo 或玩具模型;不是 ACE-Step。 |
| 【REAL GPU 實驗】 | 真實 ACE-Step 1.5 LoRA 的訓練、生成或量測。對這些真實產物所做的 CPU 離線分析(重播真實 reward、對真實音檔做反事實編輯、統計檢定)也歸在這一類,並註明「離線」。 |

### 路徑慣例

- 程式路徑都相對於公開 repo 根目錄。`temporal_nft/` 是 Temporal DiffusionNFT 的公開副本;`scripts/`、`rm/` 是早期 DDPO 與 RM 程式;研究文件在 `research/local_2026-12-13/`(Phase II/III、overnight)、`research/local_2026-12-14/`(Phase IV、RM robustness、時間信任域、real gradient D1)與 `research/local_2026-12-15/`(12/15 報告)。下文把 `research/local_2026-12-14/rm_robustness/` 簡寫為 `rm_robustness/`。
- 標「私有 repo」的程式不在公開 repo(例如含叢集路徑的 launcher、時間信任域訓練包裝 `<private>/ttr_train.py`、組員的逐秒 RM 訓練程式 `<private>/reward_model/`)。
- 12/14 晚間的分析文件(`rm_robustness/TEMPORAL_TRUST_REGION.md`、`rm_robustness/TEMPORAL_PROFILE_RESULTS.md`)已隨本次里程碑一起公開在 `research/local_2026-12-14/rm_robustness/`。
- 最終確認集一律稱 **frozen_candidate_list**。本文所有實驗都沒有讀取或使用它。

### 共同記號

| 記號 | 意義 |
|---|---|
| $i=1,\dots,G$ | 同一個 prompt 的 $G$ 個樣本(正式設定 $G=4$) |
| $t=1,\dots,T$ | 秒(credit bin);30 秒音樂 $T=30$。**數學式用 1 起算,程式是 0 起算** |
| $f$、$F$、$C$ | latent frame、frame 數($F=750$,每秒 25 frame)、channel 數($C=64$) |
| $t(f)$、$n_t$、$a_t$ | frame 所屬的秒、第 $t$ 秒的 frame 數、$a_t=n_t/F$(正式設定每秒 25 frame,$a_t=1/30$) |
| $m_{it}$、$q_{it}$ | 有效遮罩、正規化時間質量 $q_{it}=m_{it}M_{it}/\sum_s m_{is}M_{is}$($M$ 為 frame 質量) |
| $r_{it}$ | 逐秒 reward(RM 輸出) |
| $R_i=\sum_t q_{it}r_{it}$ | 整首(clip-level)reward |
| $\sigma=\mathrm{std}_i(R_i)$ | **母體**標準差(`unbiased=False`);$\tilde\sigma=\sigma+10^{-4}$ |
| $a_i=(R_i-\bar R)/\tilde\sigma$ | 全域(整首)advantage |
| $\ell_{it}$、$\lambda$ | 局部(時間)credit、局部強度(程式的 `strength`) |
| $\tilde a_{it}=a_i+\lambda\ell_{it}$ | 合成 credit |
| $L$ | `adv_clip`,正式值 5 |
| $v_\theta$、$v_{\rm old}$、$v_{\rm ref}$ | 目前、old(rollout)、reference 策略的速度場 |
| $D$、$D_t$ | 全域與逐秒 reference deviation(§15、§16) |
| $c$ | reference 項係數(正式 $c=10^{-4}$);§17–§19 的 $c$ 由控制器調整 |
| $u$ | 更新次數(update);每次更新 4 個 rollout,所以 2560 / 1280 / 640 樣本 = 640 / 320 / 160 次更新 |

### 臂(arm)名稱

| 臂 | 定義 | 程式 |
|---|---|---|
| A0 | reference(LoRA $B=0$,不訓練) | — |
| A1 | DDPO(TNFT 版) | `method=ddpo` |
| A2 | 時間 credit 版 DDPO | `method=local_ddpo` |
| A3 | 標準 DiffusionNFT(整首 advantage) | `method=standard` |
| A4 | 未置中的逐秒加法 | `direct_additive` |
| A5 | 只做列(整首)置中 | `clip_centered` |
| A6 | double centring | `double_centered` |
| A7 | A5 的局部項 + 保留整首平均的 box 投影 | `global_preserving`(預設 mapping = `projection`) |
| A8 | A6 + 聯合投影(box、列平均、逐秒零和) | `double_centered` + `mapping=joint` |
| B1 | A7 + 時間置換 placebo | `global_preserving` + `temporal_permutation` |
| A6_perm | A6 + 時間置換 placebo | `double_centered` + `temporal_permutation` |
| R0A3 / R0A6 | 先做 R0-body reward 改寫(§14),再用 A3 / A6 | launcher 包裝 |
| DMA6 | A6,降學習率做位移匹配(§15) | launcher 包裝 |
| PDA6 | A6,reference 係數由 dual 控制器 v2 調整(§19) | 私有 repo |
| PD3A6 / M23A6 | A6 + 控制器 v3,$p=1$ / $p=2$ 時間信任域(§17) | 私有 repo |

### 名稱衝突(本文的處理)

來源中有不少同名異義,本文一律加前綴:
- **R0**:正式訓練家族(標準步長的 NFT 設定,相對於大步長的 rubric 實驗 R1 / R2)≠ **R0-body**(§14 的 reward 改寫)。
- **R1 / R2**:rubric 大步長實驗 ≠ Phase II 命題 R1(位移不變)≠ Phase III 命題 R1(隨機 std)。本文寫成「rubric R1/R2」、「P2-R1」、「P3-R1」。
- **A1–A4**:臂名 ≠ Phase II Adam 位移命題(寫成「Adam-A1」等)≠ Phase III A1/A2。
- **M2**:時間信任域的冪平均 $M_2$ ≠ 審查文件的 MAJOR finding 編號。
- **W1**:Phase II 最佳尾段權重(P2-W1)≠ Phase IV 影響核(P4-W1)。
- **C1/C2**:Phase III clipping 命題(P3-C1/C2)≠ Phase IV 方法候選 ≠ TTR 前置條件 C1–C3 ≠ 量測對比 C2–C6。
- **E0–E9**:Phase IV 命題(P4-E*)≠ Phase III 合成環境 ≠ overnight 實驗編號。

### 共同訓練設定(Temporal DiffusionNFT 正式設定)

來源:`temporal_nft/configs/standard_nft.json`、`temporal_nft/scripts/train.py`。
- 生成器 ACE-Step 1.5 SFT,30 秒,instrumental,conditional CFG-free(guidance 1.0),Euler ODE 50 步,shift 1.0。
- LoRA $r=8$、$\alpha=8$、dropout 0,只加在 q/k/v/o;LoRA 參數用 fp32 master。共 5,505,024 個可訓練參數。
- 每次更新:1 個 prompt × $G=4$ 個 rollout(old 策略生成);每個樣本隨機抽 4 個 sampler timestep 做訓練;AdamW(lr $10^{-5}$、weight decay 0.01,PyTorch 預設 $\beta_1=0.9$、$\beta_2=0.999$);梯度裁剪 max norm 1.0;$\beta_{\rm NFT}=1$;$L=5$;$c=10^{-4}$;old 策略衰減 type 1。
- 評估:24 個 development prompt,每臂每 prompt 一首;配對 prompt bootstrap $B=10000$;家族內 Holm 校正;跨 seed 用 DerSimonian–Laird。硬體依面板而異:seed 46 家族全部在 RTX 5070 Ti;seed 42 的 A0 / A3 / A6 量測面板在 RTX 5070 Ti,seed 42 的 DDPO 公平調參面板與 seed 43 / 44 面板在 RTX 5090(所以 seed 42 的「DDPO − A0」是跨卡比較，見 BENCHMARK.md §1、§8)。**只在同卡、同家族的面板內做配對比較。**

---

## §1 Diffusion / flow matching 基礎(ACE-Step 的用法)

### 1.1 問題
需要一個能對「整首或逐秒的 reward」做策略最佳化的生成器表示。ACE-Step 1.5 是 latent DiT,用 rectified flow 訓練;我們只訓練 LoRA。

### 1.2 公式

**Rectified flow 插值與速度目標。** 對乾淨 latent $x_0\in\mathbb R^{F\times C}$(本專案 $[1,750,64]$)與高斯雜訊 $\epsilon$:
$$x_t=(1-t)\,x_0+t\,\epsilon,\qquad t\in[0,1],\qquad v^\star(x_t,t)=\epsilon-x_0 .$$
模型預測 $v_\theta(x_t,t,\text{cond})$,flow matching 損失為 $\mathbb E\lVert v_\theta-(\epsilon-x_0)\rVert^2$。由插值式可得乾淨樣本的一步估計
$$\hat x_0=x_t-t\,v_\theta(x_t,t). \qquad \text{【已證明(數學)】(代數恆等式)}$$

**時間網格與 shift。** `scripts/ddpo_train.py` 的 `time_grid`:$t_j=1-j/N$($j=0,\dots,N$),shift $s\neq1$ 時 $t\leftarrow s\,t/(1+(s-1)t)$。正式 NFT 設定 shift = 1。

**Euler ODE 取樣(NFT 用)。** $x_{t_{j+1}}=x_{t_j}+(t_{j+1}-t_j)\,v_\theta(x_{t_j},t_j)$,50 步,guidance 1.0(conditional、CFG-free)。這是 ACE-Step 內建 sampler,沒有隨機性,所以 NFT 不需要 transition 機率。

**Flow-SDE 取樣(DDPO 用)。** `scripts/ddpo_train.py` 第 9–10 行與 `sde_mean_std`:
$$\mu=x\Big(1+\frac{s^2}{2t}\Delta t\Big)+v\Big(1+\frac{s^2(1-t)}{2t}\Big)\Delta t,\qquad \mathrm{std}=s\sqrt{-\Delta t},\qquad s=a\sqrt{\frac{t}{1-t}}$$
其中 $\Delta t<0$,$t=1$ 時分母的 $1-t$ 換成 $1-t_1$,$a$ 為 `noise_level`(正式 0.7)。每一步是高斯 transition $\mathcal N(\mu,\mathrm{std}^2I)$,所以可以算 log-probability。【已證明(數學)】(程式轉寫;推導是 Flow-GRPO 類 SDE 的標準形式,本專案沒有重新證明其邊際一致性)

### 1.3 實作
- NFT:`temporal_nft/tnft/generator.py`(`NFTGenerator`,包裝 ACE-Step;`velocity()` 算 $v$,`sample(old=...)` 用 old 或 current 參數取樣,`update_old()` 更新 old 參數)。訓練時每個樣本取 4 個 timestep 子集(`randperm(steps)[:4]`),以 $x_t=(1-t)x_0+t\epsilon$ 重新加噪,並各做一次 old、reference、current 三個 forward。
- DDPO(早期):`scripts/ddpo_train.py`(APG guidance 7.0、無 momentum,Flow-SDE 20 步全部用來訓練,10 秒音檔)。

### 1.4 假設與限制
- NFT 的訓練狀態 $x_t$ 是由 rollout 終點 $x_0$ 重新加噪得到,不是取樣軌跡上的狀態。
- DDPO 用 SDE 取樣,評估與正式 NFT 用 ODE 取樣;兩者的生成分布不同。
- 本節沒有實驗結果;它是後面所有方法的共同底層。

---

## §2 DDPO(含時間 credit 版)

### 2.1 原始問題
直接用 RL 讓 ACE-Step 生成高 reward 的音樂。DDPO 把每一個去噪步當成 MDP 的一步,用 PPO 型的比值裁剪更新。

### 2.2 公式

**Log-probability。** 每步高斯 transition 的 log-density,對所有元素取**平均**(`scripts/ddpo_train.py`;TNFT 版 `temporal_nft/tnft/ddpo.py` 用 joint log-prob 差除以 $F\cdot C$,等價於逐元素平均):
$$\Delta_j=\frac{1}{FC}\big[\log p_\theta(x_{j+1}\mid x_j)-\log p_{\rm old}(x_{j+1}\mid x_j)\big],\qquad \rho_j=\exp(\mathrm{clamp}(\Delta_j,\pm20)).$$

**Advantage。** 早期版本:對每個 reward key 在組內 z-score,用**無偏**標準差(ddof = 1)加 $10^{-4}$,再裁到 $\pm5$。TNFT 版:與 NFT 共用 `credit_weights`(母體標準差)。

**PPO 損失。**
$$\ell^{\rm clip}(\rho,A)=\max\big(-A\rho,\ -A\,\mathrm{clip}(\rho,1-\varepsilon,1+\varepsilon)\big),\qquad \varepsilon=10^{-4}.$$

**KL 項(對 reference)。** 兩個高斯 transition 同變異時
$$\mathrm{KL}_j=\frac{\overline{(\mu_\theta-\mu_{\rm ref})^2}}{2\sigma_j^2},\qquad \mathcal L=\ell^{\rm clip}+\beta_{\rm KL}\,\mathrm{KL}.$$
【已證明(數學)】(同變異高斯 KL 的標準公式;程式逐字轉寫)

**時間 credit 版(TNFT `ddpo.py`)。**
- `ddpo`:$\mathcal L=\ell^{\rm clip}(\rho,a_i)$。
- `local_ddpo`(A2):$\mathcal L=\ell^{\rm clip}(\rho,a_i)+\lambda\sum_k q_k\,\ell^{\rm clip}(\rho_k,\ell_{ik})$,其中 $\rho_k$ 是只用第 $k$ 秒 frame 算的比值(各秒有自己的 ratio 與 active mask),$\ell_{ik}$ 是 double-centred 局部 credit。
- `segment_ddpo`:$\mathcal L=\sum_k q_k\,\ell^{\rm clip}\big(\rho_k,\mathrm{clamp}(a_i+\lambda\ell_{ik})\big)$。
- 安全檢查:old 與 current 的 log-prob 對拍誤差上限 $10^{-2}$;第一個 pass 若 $\lvert\Delta\rvert>\varepsilon/2$ 直接報錯。

**早期 LC-DDPO(`scripts/credit_assignment.py`)。** 10 秒音檔切成 $K=4$ 個 2.5 秒段;RM 在 $W=K-m+1=3$ 個 5 秒窗(hop 2.5 秒,$m=2$)上評分。對窗 reward $r_{gw}$:
$$d_{gw}=(r_{gw}-\overline{r_{g\cdot}})-\frac1G\sum_{g'}(r_{g'w}-\overline{r_{g'\cdot}}),\qquad a_{gk}=\sum_w \mathrm{cover}_{kw}\,d_{gw},$$
再減去該首的 frame 加權平均、除以 $\mathrm{std}_g R$、裁到 $\pm L$,裁剪後**重新做兩次置中**。程式 docstring 指出 cover $=I$ 且 $R=\overline r$ 時 $A_g+a_{gk}=(r_{gk}-\overline{r_{\cdot k}})/\mathrm{std}_gR$。【已證明(數學)】(程式 docstring 的恆等式)

### 2.3 實作
- 早期:`scripts/ddpo_train.py`(8 prompt × $G=8$、10 秒、lr $3\times10^{-4}$、LoRA $r=16$、$\alpha=32$、AdamW wd $10^{-4}$、grad clip 1.0、每 epoch 2 個 optimizer step、PPO $\varepsilon=10^{-4}$、KL $\beta$ 預設 0)、`scripts/ddpo_temporal_train.py` + `scripts/credit_assignment.py`(LC-DDPO 與 placebo)。
- TNFT 版:`temporal_nft/tnft/ddpo.py`(預設 2 個 pass、$\varepsilon=10^{-4}$、$\beta_{\rm KL}=0.04$);DDPO 不記錄 reference deviation,改用 transition-KL guard(20 次平均 > 0.05 中止)。

### 2.4 與前一代的差異
早期版本是本專案第一個 RL 管線(MusicPrefs 偏好 RM、10 秒);TNFT 版改用逐秒 RM、30 秒、與 NFT 共用 credit 與評估。

### 2.5 假設
SDE transition 是高斯、old 與 current 的 log-prob 可對拍;PPO 裁剪範圍很小($10^{-4}$),所以實際上接近 on-policy policy gradient。

### 2.6 真實實驗結果

**早期 DDPO(MusicPrefs RM,10 秒;來源 `notes/overnight_report.md`、`notes/night3_report.md`)【REAL GPU 實驗】**
- 測試集 2212 個配對,rm_ab 分數相對 base:
  - B(加 KL $\beta=0.04$)**+0.0524 [+0.0448, +0.0596]**,勝率 0.6189;rm_dragon +0.0773;Audiobox PQ +0.0492。
  - A(不加 KL)**−0.1071 [−0.1237, −0.0907]**:把靜音填滿、變大聲(PC +0.84),是 reward hacking。
  - Best-of-N 對照:N = 1 / 4 / 16 的 rm_ab 為 0.527 / 0.803 / 1.001。
- KL 掃描:$\beta=0.01$ **+0.1219 [+0.1128, +0.1311]**;$\beta=0.10$ +0.0551;$\beta=0.30$ +0.0153。
- 長訓練:180 epoch **+0.1910 [+0.1802, +0.2019]**,勝率 0.865,尚未飽和。run 之間 SD 約 0.012,小於 0.025 的差異不解讀。
- LC-DDPO(`notes/lc_report.md`):LC − DDPO **+0.063**,Holm $p=0.038$;120 epoch 時 LC +0.202 對 DDPO +0.127($p\approx0.11$,不顯著)。

**TNFT 版 DDPO(逐秒 RM,30 秒)【REAL GPU 實驗】**
- lr $10^{-5}$ 時 A1 / A2 相對 A0 只有 +0.0001(幾乎沒動);lr 篩選 $10^{-5}$ / $10^{-4}$ / $3\times10^{-4}$:+0.002 / +0.021 / +0.031。
- 公平調參後的 A1(lr $3\times10^{-4}$,2560 樣本,seed 42)對 A0:PQ **+0.18 [+0.04, +0.32]**(Holm $p=0.38$),CE **+0.40**(Holm $p=0.004$),RM +0.195(Holm $p=0.012$)。A1 − A3:PQ +0.28 [+0.15, +0.43],RM −0.065 [−0.130, −0.002]。考慮 seed 變異($\tau^2=0.0125$)後 DDPO − A0 的 PQ 區間為 [−0.08, +0.44]。(來源:`research/local_2026-12-15/reports/` 15:00 報告、fairness panel)
- DDPO 的時間偏離剖面是平的:$G=5.3\times10^{-3}$、$T_5=0.168$,但 PQ 7.66 是 seed 42 家族最高(§16)。
- seed 46 的 DDPO(`rm_robustness/ddpo_s46/DDPO_S46_PREREG.md`):已預先登記,**沒有結果 → 資料不足**。

### 2.7 失敗原因與限制
- 不加 KL 時會 reward hacking(填靜音、變大聲)。
- 早期結果用的是 MusicPrefs RM,與 TNFT 的逐秒 RM 不同,不能直接比較。
- TNFT 版 DDPO 的 lr 只在 seed 42 篩選;CE 的 Holm 顯著只在 seed 42。

### 2.8 是否值得繼續
值得當**強基線**:在獨立評估器上它是 seed 42 家族品質最好的方法之一。seed 46 的對照(R0A6 對 A1)已登記但未跑。

---

## §3 DiffusionNFT(Negative-aware FineTuning)

### 3.1 原始問題
DDPO 需要 SDE 取樣與 transition 機率;DiffusionNFT 直接在 flow matching 目標上做「正 / 負」隱式策略,可以用 ODE sampler,而且每個 frame 可以有自己的權重,天然適合時間 credit。

### 3.2 公式(`temporal_nft/tnft/objective.py`,移植自官方 `train_nft_sd3.py` 第 929–970 行,上游 commit cbb14f84)

對樣本 $i$、訓練 timestep $t_i$、加噪狀態 $x_{t}$、乾淨 latent $x_0$:
$$v^+=\beta_{\rm NFT}\,v_\theta+(1-\beta_{\rm NFT})\,v_{\rm old},\qquad v^-=(1+\beta_{\rm NFT})\,v_{\rm old}-\beta_{\rm NFT}\,v_\theta,$$
$$\hat x^\pm=x_t-t\,v^\pm,\qquad d^\pm_i=\mathrm{sg}\Big(\max\big(\overline{\lvert\hat x^\pm_i-x_{0,i}\rvert},10^{-5}\big)\Big)\ (\text{fp64}),$$
$$\ell^\pm_{ifc}=\frac{(\hat x^\pm_{ifc}-x_{0,ifc})^2}{d^\pm_i},\qquad \mathrm{avg}_i(X)=\frac{\sum_{f,c}m_{if}X_{ifc}}{C\sum_f m_{if}},$$
$$\mathcal P_i=\frac{L}{\beta_{\rm NFT}}\ \mathrm{avg}_i\big(w_{if}\,\ell^+_{if\cdot}+(1-w_{if})\,\ell^-_{if\cdot}\big),\qquad D_i=\mathrm{avg}_i\big((v_\theta-\mathrm{sg}(v_{\rm ref}))^2\big),$$
$$\mathcal L=\frac1B\sum_i\big(\mathcal P_i+c\,D_i\big).$$
$\mathrm{sg}$ 表示 detach。frame 權重 $w_{if}=w_{i,t(f)}$ 由 §6 的 credit 給出;A3 時 $w_{if}=w^g_i=\mathrm{clip}\big(\tfrac12+\mathrm{clip}(a_i,\pm L)/(2L),0,1\big)$。

**一階梯度(P3-N1)。** 若 $d^+=d^-=d_i$(共同分母):
$$\frac{\partial\mathcal P_i}{\partial v_{if}}=-\frac{2t_i}{d_i\,FC}\,\mathrm{clip}(\tilde a_{i,t(f)},-L,L)\,e_{if},\qquad e_{if}=\hat x^{\rm old}_{0,if}-x_{0,if}.$$
所以一階上 NFT = 「以 credit 加權的 flow matching」,$\beta_{\rm NFT}$ 消失。autograd 與公式最大差 $2.8\times10^{-17}$(涵蓋飽和、frame mask、$\beta=0.3$)。【已證明(數學)】(`research/local_2026-12-13/phase3/math/MATH_PHASE3.md` §1)

**逐 frame 最佳解(P4-N2)。** 假設 $v_\theta$ 函數空間自由、$v_{\rm old}(x_t)=\mathbb E[u\mid x_t]$($u=\epsilon-x_0$)、共同固定分母、$w_m$ 視為 $x_0$ 的固定函數:
$$v^\star_m(x_t)=v_{{\rm old},m}(x_t)-\frac{2}{\beta_{\rm NFT}\,t}\,\mathrm{Cov}\big(w_m(x_0),x_{0,m}\mid x_t\big).$$
數值精確到 $4.4\times10^{-16}$。勘誤:必須是固定共同分母;反例 $d=(1,4)$ 時 0.5 對 0.8。【已證明(數學)】(假設下;`research/local_2026-12-14/phase4/math/MATH_PHASE4.md` §5)

**Old 策略。** 每次 optimizer step 後 $\theta_{\rm old}\leftarrow \eta\,\theta_{\rm old}+(1-\eta)\,\theta$。type 1:$\eta=\min(0.5,\,0.001\,u)$;type 2:$\eta=\min(0.999,\max(0,(u-75)\cdot0.0075))$。

### 3.3 實作
- 損失 `temporal_nft/tnft/objective.py::nft_loss`;訓練迴圈 `temporal_nft/scripts/train.py`:rollout 用 old 策略;每樣本 4 個 timestep;損失除以 $G\cdot(\text{timestep 數})$ 後 backward(microbatch 1);一次 clip、一次 AdamW、一次 old 更新。
- 多 prompt 版(rubric R2,$B=8$ prompt / 更新):reward 每個 prompt 置中,再除以一個 batch 層級的 std(`batch_credit`);只支援 clip mapping。

### 3.4 與前一代(DDPO)的差異
不需要 SDE 與 transition 機率;用 ODE sampler;每個 frame 可以有自己的權重 $w_{if}$;reference 項是速度場均方差 $D$,不是 KL。

### 3.5 假設
$d^\pm$ 被 detach;一階分析需要 $d^+\approx d^-$;$w\in[0,1]$(超出範圍由 mapping 處理)。

### 3.6 真實實驗結果【REAL GPU 實驗】
- 正式 640 樣本(held-out dev test 300 首、3 seed,t 分布 df = 2;RM validation 分數):A3 − A0 **+0.0048 [+0.002, +0.008]**。
- 長訓練 2560 樣本:A3 +0.260(三個 seed +0.262 / +0.217 / +0.302)。
- 對 A0 的獨立評估(15:00 報告,seed 46):A3 在 PQ 上沒有顯著傷害;A6 − A3 的跨 seed 統合見 §6。
- DDPO 的 KL 保護在 NFT 中對應 $c=10^{-4}$ 的 reference 項;但 $c\cdot D$ 約 $10^{-7}$ 量級,相對 policy loss「幾乎沒有作用」(`rm_robustness/update_scale/T3_PREREG.md`)。

### 3.7 限制
- 正式 $c$ 太小,不構成實質約束(§15)。
- 正式步長下(lr $10^{-5}$)A3 的 RM 增益小。

### 3.8 是否值得繼續
值得:這是所有時間 credit 方法的底座,也是 A3 對照組。

---

## §4 Reward model

本專案用過三個 RM。TNFT 的所有實驗只用第三個(逐秒 RM,凍結,權重 sha256 前後綴 `cd81ecea…ecb2a2`)。

### 4.1 rm_ab(Audiobox embedding + Bradley–Terry;早期 DDPO 用)
- **問題:**用 MusicPrefs 的人類偏好訓練一個可微的整首 reward。
- **資料:**MusicPrefs,5040 首、2515 個配對、7 個系統;標籤 a 勝 = 1、b 勝 = 0、平手 = 0.5。
- **公式:**Audiobox embedding(4 × 768 = 3072 維)→ MLP(hidden 256、GELU、dropout 0.2)→ 純量 $s$;Bradley–Terry 損失 $-[y\log\sigma(s_a-s_b)+(1-y)\log\sigma(s_b-s_a)]$,訓練時加每系統偏移,使用時移除。lr $10^{-3}$、wd $10^{-2}$,5-fold prompt 分組 CV。
- **實作:**`rm/train_rm.py`、`rm/audiobox_features.py`。
- **結果:**DDPO 用的 head(emb_soon_s0)只用 reward 的 CV 準確率 **0.6988**(加系統偏移 0.7108);只用系統身分的 BT 基線 0.6231。【REAL GPU 實驗】(離線特徵)
- **限制:**文件中準確率有三個寫法(0.6988 / 0.703 / 0.71),見文末矛盾清單。

### 4.2 rm_dragon(CLAP 特徵 + RBF kernel BT)
- `rm/clap_features.py`、`rm/dragon_features.py`、`rm/train_rm_dragon.py`。用 `larger_clap_general` 特徵,CV 準確率 0.7238。
- `larger_clap_music` 的權重壞掉(文字塔是隨機初始化),用它得到的 v1 結果(0.5546–0.5911)全部作廢。【REAL GPU 實驗】(離線特徵)

### 4.3 逐秒 RM(TNFT 全部實驗使用)
- **問題:**需要每一秒的 reward $r_t$,才能做時間 credit。
- **資料:**AIME Music Quality,7800 個比較、1300 首、13 個系統,沒有平手、沒有同系統配對;切分 6228 / 780 / 780。
- **架構:**MERT-v1-330M 最後一層(1024 維,24 kHz,10 秒 chunk);第 $t$ 秒的特徵為 $[t-2,\,t+3)$ 秒視窗內 MERT frame(75 frame/s)的平均;head 為 Linear(1024,128) → GELU → Dropout(0.3) → Linear(128,1),輸出 $r_t$。
- **整首分數與損失:**
$$R=\frac{\sum_t r_t\,m_t}{\max(1,\sum_t m_t)},\qquad \mathcal L_{\rm BT}=-\log\sigma(R_{\rm win}-R_{\rm lose}).$$
**只在整首層級**做 BT 監督;逐秒 $r_t$ 從來沒有被直接監督。
- **訓練:**AdamW lr $3\times10^{-5}$、wd $10^{-2}$、batch 32;依 validation BCE 選第 3800 步。
- **準確率:**validation 0.658(只用系統身分的基線 0.687);test 0.699(系統基線 0.685)。【REAL GPU 實驗】
- **實作:**組員的私有 repo(`<private>/reward_model/`);TNFT 端的介面 `temporal_nft/tnft/reward.py::AIMEAdapter`(載入時檢查 sha256)。合成 reward `SyntheticRMSAdapter`(交替 RMS 目標 0.12 / 0.025)只用於測試。
- **逐秒對齊:**`train.py::aggregate` 把 RM 輸出聚合到 `credit_resolution_seconds`(正式 1 秒);`frame_map` 以 frame 中心 $(f+0.5)\cdot30/F$ 秒對應到 bin。

### 4.4 已知限制(逐秒 RM)
1. **逐秒定位沒有驗證。** 監督只在整首層級,$r_t$ 只是「能讓平均值排序正確」的分解。【理論假說】
2. **validation 準確率低於系統身分基線**(0.658 < 0.687):RM 可能大量編碼「哪個系統生成的」。【REAL GPU 實驗】
3. **尾段 / 淡出偏差。** 20 秒音檔上,原始文件記錄逐秒總和的 79% 來自最後 5 秒;最低的兩秒有 96–98% 落在最後 3 秒。反事實編輯(§13)顯示,在結尾加雜訊會讓 RM 尾段分數 +1.2 到 +1.3,而 PQ 下降。【REAL GPU 實驗】(離線)
4. **RM 的尾段懲罰是「放大」不是「完全錯」**(新證據,seed 46,`rm_robustness/benchmark/FINE_PROFILE_RESULTS.md`):A0 的自然淡出被 RM 罰 **−5.36 [−6.15, −4.62]** 個主體 SD;Audiobox PQ 不罰(**+0.16 [−0.14, +0.46]**,CI 含 0);CU **−0.53 [−0.83, −0.23]**;CE **−2.31 [−2.73, −1.91]**。淡出窗內容較少,CE 下降是合理的,RM 的懲罰約為 CE 的 2.3 倍。【REAL GPU 實驗】(筆電 GPU 評估,未訓練)
5. MERT 10 秒 chunk 邊界可能造成假影(文件提到,未量化)。【理論假說】
6. RM 的 MuQ / Audiobox 交叉檢查:低通 4 kHz 讓 PQ −0.80,但 RM 只 −0.23(RM 對頻寬損失不敏感)。【REAL GPU 實驗】(離線)

### 4.5 是否值得繼續
RM 本身凍結不改(研究設計固定)。若有新 RM,建議先跑 `rm_robustness/code/` 的重尾檢查與反事實面板。

---

## §5 Clip-level reward 與 temporal reward

### 5.1 問題
整首 reward $R_i$ 只告訴模型「這首比同組好多少」,不告訴「哪幾秒好」。逐秒 RM 給出 $r_{it}$,希望把 credit 分到時間上。

### 5.2 公式與性質
- 整首 advantage:$a_i=(R_i-\bar R)/\tilde\sigma$,$\lvert a_i\rvert\le\sqrt{G-1}$(自正規化,與 $\sigma$ 無關)。【已證明(數學)】(P3-R1(i))
- 逐秒常數位移不變(P2-R1):對任何只依 $t$ 的位移 $b_t$,把 $r_{it}$ 換成 $r_{it}+b_t$,standard、double_centered(global 或 position 正規化)、joint(A8)、batch_credit 的 credit 完全不變。關鍵式 $(r_{it}+b_t)-(\bar r_t+b_t)-(R_i+\bar b)+(\bar R+\bar b)=r_{it}-\bar r_t-R_i+\bar R$。368 個真實群組最大差 $\le2.9\times10^{-15}$。不涵蓋逐秒縮放與 running std。【已證明(數學)】+【REAL GPU 實驗】(離線重播)
- 對齊度(P2-L1):A6 的合成 credit 對自己那一秒的相關,iid 同變異時
$$\rho(\lambda)=\frac{\sqrt T\,[(1-\lambda)/T+\lambda]}{\sqrt{1+\lambda^2(T-1)}},\quad T=30:\ \rho(0)=0.183,\ \rho(0.25)=0.898,\ \rho(1)=1 .$$
【已證明(數學)】。第一版「真實資料 $\lambda\approx0.5$ 最好」被撤回(iid 模擬也出現同樣形狀,是統計量假象)。
- 最佳尾段權重(P2-W1′):模型 $r_t=q+e_t$($t\le24$)、$r_t=q+\beta z+e_t$($t>24$),$R_w=(\sum_{\rm body}r+w\sum_{\rm tail}r)/(24+6w)$,相關雜訊時
$$w^\star=\frac{S_b-4C}{4(S_t+36B)-C}.$$
第一版漏交叉項(得 0.30),修正後 0.18–0.28。【已證明(數學)】(模型下)+【REAL GPU 實驗】(以 120 首音檔估參數)

### 5.3 真實結果
- 訓練 reward 尾段權重 0.25(Phase II):exploitation 指標 0.739 → 0.671,與 PQ / CE 的 Spearman 0.504 / 0.642(最高)。【REAL GPU 實驗】(離線評估)
- 尾段轉換(n = 216):在第 27 秒後填連續聲音使整首 RM +0.145,尾 6 秒 +0.584;在第 24 秒結束並淡出 −0.412。安靜結尾的 RM 明顯較低(−1.61 對 −0.42)。【REAL GPU 實驗】(離線)

### 5.4 限制與是否繼續
逐秒 reward 的尾段偏差是後面所有問題的根源(§13、§14)。reward 端的修正(尾段權重、R0-body)值得繼續;純 credit 端的修正見 §6–§10。

---

## §6 時間 credit 公式的各代

### 6.1 共同骨架(`temporal_nft/tnft/credit.py::credit_weights`)
$$\tilde a_{it}=a_i+\lambda\,\ell_{it},\qquad \text{candidate}_{it}=\tfrac12+\frac{\tilde a_{it}}{2L},\qquad w_{it}=\text{mapping}(\text{candidate}).$$
預設 mapping 為 `clip`:$w=\mathrm{clip}(\text{candidate},0,1)$。$\bar r_t=\sum_i m_{it}r_{it}/\sum_i m_{it}$。

| 代 | 名稱 | 局部項 $\ell_{it}$(程式) | mapping |
|---|---|---|---|
| A3 | standard | $0$ | clip |
| A4 | direct_additive | $(r_{it}-\bar R)/\tilde\sigma$ | clip |
| (舊) | direct | $(r_{it}-\bar r_t)/\tilde\sigma-a_i$ | clip |
| — | group_centered | $(r_{it}-\bar r_t)/\tilde\sigma$ | clip |
| A5 | clip_centered | $(r_{it}-R_i)/\tilde\sigma$ | clip |
| A6 | double_centered | $\ell^0=(r_{it}-R_i)/\tilde\sigma$;$\ell^1=\ell^0-\frac{\sum_i m_{it}\ell^0_{it}}{\sum_i m_{it}}$;$\ell=\ell^1-\sum_t q_{it}\ell^1_{it}$ | clip |
| A7 | global_preserving | 同 A5 | projection(§10) |
| A8 | double_centered | 同 A6 | joint(§10) |

其他選項:
- `normalization="position"`:$\ell\leftarrow\ell\,\tilde\sigma/(s_t+10^{-4})$($s_t$ 為第 $t$ 秒的組內 std),再列置中。
- smoothing(multiscale 1,2,5,10,15,30 秒;moving average $\lvert d\rvert\le2$;gaussian $\sigma=1$)後再列置中。
- placebo:`temporal_permutation`(整組共用一個時間置換)、`sample_shuffle`(樣本錯位 + RMS 匹配)、`random_zero_mean`、`reverse`、`shift`(循環平移 5 bin)、`average`。
- `sigmoid`:$w=\sigma(2\tilde a/L)$;`bounded_affine`:$\delta_{it}=\lambda\ell_{it}/(2L)$,$w=\mathrm{clip}(w^g_i+s_i\delta_{it},0,1)$,$s_i=\min\big(1,\min_t \text{limit}_{it}\big)$,limit 為 $(1-w^g_i)/\delta$($\delta>0$)或 $w^g_i/(-\delta)$($\delta<0$)。
- λ 排程:`lambda_at_update` 用 knots(step 或 linear,非遞增);例如 `[[260,1.0],[340,0.25]]`(第 300 次更新 $\lambda=0.625$)。

### 6.2 各代的問題與差異
- **A4**:最直接的「逐秒加上去」。沒有置中,共同的時間輪廓(例如所有樣本都淡出)會被當成 credit,尾段平均 credit −4.2,飽和 14%。
- **A5**:扣掉自己整首的水準,保住「每首平均 = $a_i$」(裁剪前),但沒扣掉「所有樣本共有的位置效應」;尾段平均 −4.3,飽和 12%。
- **A6**:再扣掉每秒的組內平均(double centring),位置效應被移除;尾段平均 0.0,飽和 3%。舊 direct 臂在完整遮罩下與 A6($\lambda=1$)代數相同(程式註解)。
- **A7**:A5 + 保留整首權重平均的 box 投影,想修正裁剪破壞的平均。
- **A8**:A6 + 聯合投影,讓 box、列平均、逐秒零和同時成立。

### 6.3 真實實驗結果【REAL GPU 實驗】
- 正式 640 樣本(held-out RM validation、3 seed、df = 2):A6 − A0 **+0.0387 [+0.011, +0.067]**(勝率 0.75);A6 − A5 +0.0313 [+0.019, +0.044];A7 − A0 +0.0103;A4 − A0 +0.0093;A5 − A0 +0.0073;A3 − A0 +0.0048 [+0.002, +0.008]。
- 2560 樣本:A3 +0.260;A6 +0.323 / +0.279 / +0.348;**A7 −1.070(崩潰)**;A5 seed 42 崩潰(val −0.982、reference deviation 2.25);B1 +0.182。
- Phase B(2560):A6 − A3,12 seed **+0.03117 [+0.00417, +0.05817]**(Holm 0.025);A6 − A6_perm,9 seed +0.11399(Holm 0.0078)。
- **但獨立評估器反向**:A6 − A3 四個 seed(42/43/44/46)DerSimonian–Laird 統合:PQ **−0.27 [−0.43, −0.10]**($\tau=0.11$、$I^2=44\%$)、CE −0.44 [−0.70, −0.18]、CU −0.54 [−0.75, −0.32]、MuQ −0.076 [−0.10, −0.05];取消淡出比例 +0.88 [0.81, 0.94]。seed 46 A6 − A0:PQ −0.47 [−0.77, −0.14](Holm 0.28)、CU −0.80(Holm 0.018)、MuQ −0.10(Holm 0.016)。
- 結論:A6 的 RM 增益主要來自學會「不淡出」,是對 RM 尾段偏差的 reward hacking(§13)。

### 6.4 是否值得繼續
A6 的 credit 本身(移除位置效應)在數學上是對的;問題在它忠實地放大了 RM 的尾段偏差與更新尺度(§14、§15)。單獨的 A6 不建議;R0-body × A6 與時間信任域是後續方向。

---

## §7 Double centring 的性質

設完整遮罩、均勻 $q$,$H_G=I-\frac1G\mathbf 1\mathbf 1^\top$、$H_T$ 同理。
1. **正交投影**:$\mathrm{DC}(X)=H_GXH_T=X-\bar X_{\cdot t}-\bar X_{i\cdot}+\bar X$,對稱、冪等,零空間 $\{\alpha\mathbf 1^\top+\mathbf 1\beta^\top\}$,值域 $\{M:M\mathbf 1=0,\ \mathbf 1^\top M=0\}$。與 `credit_weights` 一致到 $10^{-10}$。【已證明(數學)】
2. **A6 恆等式**:共用整首 std、且局部 reward 的時間平均等於整首 reward 時,$a_i+\ell_{it}=(r_{it}-\bar r_t)/\tilde\sigma$,所以 $\tilde a_{it}=(1-\lambda)a_i+\lambda(r_{it}-\bar r_t)/\tilde\sigma$(凸組合)。MC 誤差 $1.1\times10^{-10}$;**不等長遮罩不成立**(最大 4.4、中位 0.85)。【已證明(數學)】
3. **逐秒位移不變**(§5)。【已證明(數學)】
4. **只作用在時間專屬子空間**(P3-K3):$h_{it}=\bar h_i+\delta_{it}$ 時 $\sum_tq_t\ell_{it}h_{it}=\sum_tq_t\ell_{it}\delta_{it}$;需 centring 的 $q$ 等於 loss 的 frame 質量且無飽和。【已證明(數學)】
5. **全域潛變數下無效**(P3-K4):$r_t=\sum_k\phi_k(t)z_k+\varepsilon_t$ 時 $\mu_\lambda=\mu_0$ 對所有 $\lambda$。【已證明(數學)】
6. **Credit 正交 ≠ 梯度正交**:只有 $PH=HP$ 時成立;反例中零和 credit 的梯度譜半徑 1.386。【已證明(數學)】(反例)
7. **ANOVA 解讀**:A6 是二因子 ANOVA 的交互作用項;A6(裁剪前)= A5 的逐秒置中投影(12/11 報告命題 12)。【已證明(數學)】
8. **三性質不相容**:時間平均 = $a_i$、總和 = $c_t(r_{it}-\bar r_t)$、$c_t\propto1/s_t$ 不能同時成立;反例 $G=3,T=2$。【已證明(數學)】
9. **q 加權版本**:$\min\sum q_{it}(\ell-\ell^0)^2$ s.t. 列、行加權零和,KKT $\ell_{it}=\ell^0_{it}-\mu_i-\nu_t$(signless Laplacian);等長時與 DC 相同($6.7\times10^{-16}$),不等長時舊 DC 殘差 $1.2\times10^{-2}$。patch 未套用。【已證明(數學)】
10. **投影鏈不成立**:「A5 → A7 → A6 → A8 是一串投影」是錯的;只有裁剪前的仿射部分能串起來(100 個飽和例最大差 10.0 / 7.1 / 6.4)。【已證明(數學)】(反例)

---

## §8 λ 與 credit 尺度

### 8.1 數學
- **局部項不自正規化**(P2-L2c):$G\hat\sigma^2/\sigma^2\sim\chi^2_{G-1}$,$\mathbb E[1/\hat\sigma^2]$ 放大 $(G-1)/(G-3)$;$G=4$ 為 3 倍。【已證明(數學)】
- **有效 λ 膨脹**(P3-R1(iv),已修正):
$$\kappa_G=\frac{\mathbb E[\sigma/s]}{\mathbb E[s/\sigma]\cdot G/(G-1)}=\frac{G-1}{G-2}\quad(G=4:\ 1.5).$$
初稿 $G/(G-2)=2$ 錯,MC 抓到(斜率 1.5006 ± 0.0008)。$\ell/s=\sqrt{G/(G-1)}\,t_{G-1}$,$G=4$ 時峰度無限。【已證明(數學)】+【TOY 模擬】
- **pooled std**:$\kappa=\nu/(\nu-1)$,$B=8$ 時 1.0435;公平比較需 $\lambda\times1.44$(真實 $\hat\kappa$ 1.36–1.41)。【已證明(數學)】+【REAL GPU 實驗】(離線)
- **Adam 平衡誤差**(P2-L2):$V_{\rm Adam}(\lambda)/V(1)\approx1/\rho(\lambda)$(形狀符合,量級偏小:預測 5.48、模擬 4.40)。【理論假說】+【TOY 模擬】
- **單步最佳 λ**(P3-K2):$\lambda^\star=(bc-ad)/(ae-bd)$,**只在 $ae-bd>0$ 時是上升方向**(高嚴重度錯誤已修正;200,000 組中 100,277 組方向相反)。【已證明(數學)】

### 8.2 實驗
- 合成(Phase III):λ 下限 0.25 / 0.5 幾乎不掉,退火到 0 掉 0.007–0.025;每批自適應 λ 25–57% 卡在 1,不可用。【TOY 模擬】
- 真實梯度(D1-ext,A3@2560,n = 38):snr 隨 λ 單調上升 0.005 / 0.012 / 0.022 / 0.036(λ = 0 / .25 / .5 / 1),交叉擬合 λ̂ 反而較差(0.019);A6@2560 checkpoint 上 λ = 1 讓 MSE 增加約 11%。【REAL GPU 實驗】
- seed 50 在第 160 次更新切到 λ = 0:switch − A6 −0.112(尾段 −0.543),未延伸。【REAL GPU 實驗】
- 固定 λ = 0.25、線性 1 → 0.25 的真實結果:**資料不足**(撰寫中,今晚補完)。

### 8.3 是否繼續
λ 只調強度,不改 credit 指向尾段偏差的方向;不作主線。

---

## §9 Clipping 與 double centring 的限制

- **Stein 型裁剪增益**(P3-C1/C2):$(X,Y)$ 聯合高斯、$\mathbb EX=0$ 時 $\mathbb E[\mathrm{clip}(X,\pm L)Y]=P(\lvert X\rvert<L)\,\mathrm{Cov}(X,Y)$,$\kappa_t=2\Phi(L/\sigma_t)-1$,所以裁剪降低高變異秒(尾段)的有效 λ。隨機 $s$ 時不成立(C1-d 失敗)。【已證明(數學)】+【TOY 模擬】
- **裁剪後約束破壞**:A6 裁剪後「每首平均 / 逐秒零和」最大偏差 1.94 / 10.0。【REAL GPU 實驗】(離線重播)
- **box 可行性**:可行 ⟺ $\max_i\lvert a_i\rvert\le L$;$\lvert a_i\rvert\le\sqrt{G-1}\,\sigma/(\sigma+10^{-4})<5$ 對 $G\le26$ 成立。【已證明(數學)】
- **飽和**:真實重播 λ = 1 時 A6 2.3%;A5 / A7 崩潰時裁剪比例 0.88–1.0。【REAL GPU 實驗】
- **裁剪是高 λ 穩定的關鍵**:無裁剪時 λ = 1 的 SGD 誤差是 $L=5$ 時的 4–6 倍。【TOY 模擬】
- **重尾**(RB7):全域 advantage 有界 $\sqrt{G-1}$,局部 credit 無界;孤立尖峰極限 $(T-1)\sqrt{G-1}\approx50.2$。真實檢查沒有孤立尖峰證據(峰度 $p=0.165/0.155$)。【已證明(數學)】+【REAL GPU 實驗】
- **根本限制**:double centring 只移除「所有樣本共有」的位置效應;**樣本專屬**的尾段偏差(某首不淡出被 RM 獎勵)完全保留,並被 λ 放大(§11 E8)。【已證明(數學)】

---

## §10 A7、A8 與投影方法

### 10.1 A7(row-only bounded projection)
$$w_i=\arg\min_{0\le w\le1}\sum_tq_{it}(w_t-\text{cand}_{it})^2\ \ \text{s.t.}\ \sum_tq_{it}w_t=w^g_i\ \Rightarrow\ w_{it}=\mathrm{clip}(\text{cand}_{it}-\tau_i,0,1),$$
$\tau_i$ 用 fp64 二分法 64 次求得(`bounded_projection`)。【已證明(數學)】(KKT)
- 結果:640 樣本 A7 > A3 13/13 seed($p\approx0.0002$);**2560 樣本崩潰**:−1.070,CLAP −0.125。seed 42 的 reference deviation 每 80 次更新區塊平均 $1.7\times10^{-4}$、$2.1\times10^{-4}$、$8.0\times10^{-4}$、0.014、0.27、0.80、1.40、2.42;梯度範數 0.014 → 13.1。【REAL GPU 實驗】
- 失敗解釋:只保整首平均、不保逐秒零和,共享的結尾輪廓進入全域,飽和 11–15%;「保留平均不代表保留梯度」。【理論假說】

### 10.2 A8(joint projection)
$$\min_c\tfrac12\sum m_{ik}(c_{ik}-x_{ik})^2\ \text{s.t.}\ \lvert c_{ik}\rvert\le L,\ \sum_kq_{ik}c_{ik}=a_i,\ \sum_{i}c_{ik}=0,$$
KKT $c_{ik}=\mathrm{clip}(x_{ik}-\mu_i-\nu_k,\pm L)$,對偶區塊座標上升(精確單調求根,tol $10^{-10}$,最多 2000 次);不可行時退回 A7。batch 版界 $\sqrt{B(G-1)}=4.899$($B=8,G=4$)。【已證明(數學)】
- 結果:pilot 640(seed 42)+0.058 對 A3 +0.008(單 seed);重播中 A8 的 credit 與 A6 幾乎相同(尾段 0.48 對 0.46)。【REAL GPU 實驗】
- 判定:不處理尾段偏差,沒有當主臂。

### 10.3 其他投影
- 加權投影(Phase III patch,未套用);GDC / 梯度投影 C3:晚期 checkpoint 只有 2/6 組改善,暫停。【REAL GPU 實驗】
- 12/12 報告曾以 old 策略 EMA 回饋的純量模型解釋 A7 崩潰,此解釋後來被部分撤回,本文不採用。

### 10.4 是否繼續
A5 / A7 停用;A8 不值得;投影類方法不解決 reward 偏差。

---

## §11 梯度幾何、變異、偏差、SNR

### 11.1 數學
- **梯度核分解**(P3-K1;$G$ 首 iid、固定 $\sigma$、無裁剪、$q_t=1/T$、$\Gamma_{ut}=\mathrm{Cov}(r_u,h_t)$):
$$\mu_\lambda=\frac{G-1}{G\sigma}\sum_t\Big[(1-\lambda)\sum_uq_u\Gamma_{ut}+\lambda\Gamma_{tt}\Big]=(1-\lambda)\mu_0+\lambda D .$$
純局部時 $\mu_\lambda=(1+\lambda(T-1))\mu_0$。【已證明(數學)】+【TOY 模擬】(MC PASS)
- **RB2**:$\mathbb E[\text{A6}]=(1-\lambda)\mathbb E[\text{A3}]+\lambda\,\mathrm{tr}J$;局部增量 $\Delta(J)=\mathrm{tr}J-\frac1T\mathbf 1^\top J\mathbf 1$;單步放大倍數 $m=(1-\lambda)+\lambda\ell$,$\ell=T\,\mathrm{tr}W/\mathbf 1^\top W\mathbf 1$。【已證明(數學)】(線性化、未飽和);用來解釋尾段集中是【理論假說】
- **偏差放大 E8**:$\rho(\lambda)=\frac{1+\lambda(\mathcal L_b-1)}{1+\lambda(\mathcal L_s-1)}\cdot\frac{\lVert\beta_0\rVert}{\lVert\mu_0\rVert}$;偏差比訊號更局部($\lvert\mathcal L_b\rvert>\lvert\mathcal L_s\rvert$)時 λ 放大偏差 / 訊號比。MC:帶寬 2 時 0.136 → 0.401(理論 2.95 倍)。【已證明(數學)】(對齊情形)+【TOY 模擬】
- **minimax λ**(P3-M1,Topkis):偏差界 ε 越大,穩健 λ 越小(需 $\tilde B'(0)>0$)。【已證明(數學)】

### 11.2 真實梯度【REAL GPU 實驗】(零參數更新的固定 checkpoint 診斷)
- 分解恆等式 $g_i(w)=g_{{\rm null},i}+\sum_b(w_{ib}-\tfrac12)d_{ib}$(精確)。
- REAL_GRADIENTS(init,6 組):A6 局部分量參數空間尾段占比 0.57;A6 − perm 6/6 組($p=0.016$);輸出到參數的放大 perm 也有,不是 A6 特有。
- D1-ext(A3@2560,n = 38):A3 平均梯度不可偵測($p=0.19$),局部項 $L$ 可偵測($p<10^{-4}$)→「A6 是 control variate」被否證;R0-body 後 A3_body snr −0.006($p=0.78$),可偵測訊號全部來自最後 6 秒 reward。
- D1b(A3_2560):PQ 尾段耦合 +0.0035(z 2.21),與 RM 尾段列 cosine 0.992 → 依預先登記,**否證**「尾段梯度主要在追 RM 誤差」(單 seed、一階)。
- UPDATE_SCALE(17 配對 seed):梯度範數 A6/A3 **2.08× [1.98, 2.17]**;reference deviation 比 10.8× [8.9, 12.9]。
- D1(n = 6)的 snr 高估一個數量級,已作廢;只引用 D1-ext。

### 11.3 是否繼續
D1b 型「對獨立品質的耦合」值得繼續;RM-snr 不是好目標(會把 RM 偏差算成訊號)。

---

## §12 Control variates、統計估計、UMVUE

(撰寫中,今晚補完細節;以下為已確認的核心結果)
- **RLOO 恆等式**(P4-E1):$\frac1G\sum_i(r_{ik}-\bar r_{-i,k})s_{im}\equiv C_{km}$,$C_{km}$ 對 $\Gamma_{km}$ 不偏。【已證明(數學)】(已知結果)
- **UMVUE**:在完整模型族下 $\hat C_{\rm all}$ 是 UMVUE(經典結果套用);**不能寫「RLOO 是 UMVUE」**($\mathbb E[s]=0$ 已知時族不完整,且除以 std 後不再是 U-statistic)。「一般不存在 UMVUE」已降為猜想。【已證明(數學)】(假設下)
- **U1 / U1′**:帶狀模型 $\Theta_B$ 中,二次無偏 temporal credit 估計量 $\delta_c=\delta^B_0+\sum_{\lvert k-m\rvert>B}c_{km}\overline{r_ks_m}$ 的最佳係數 $c^\star(\Sigma)$ 依賴未知 $\Sigma$,所以 $B\le T-2$ 時**不存在 UMVQUE**(例:分數相關 $\rho$ 時 $c^\star=(-\rho/2,-\rho/2)$)。是古典 CV / BLUE / MIVQUE 的特例,新穎性已下修。獨立審查:MINOR ISSUES。【已證明(數學)】
- **帶狀 + cross-fit CV**(E4,合成 T = 12、G = 8):相對變異 2.91,接近線性類下界 2.85;A6(λ = 1)為 88.9。「真實資料增益未知」。【TOY 模擬】
- **minimax CV**:最壞變異 0.628 對 band 0.745;n = 16 時估計 CV 有害(2.1×)。【TOY 模擬】
- **E9 bias-aware 收縮**:$f(v)=((1-v)S+v\varepsilon)^2+v^2\sigma^2/n$;勘誤:最壞偏差應為 $(1-v)\lvert S\rvert+v\varepsilon$。只當診斷。【已證明(數學)】
- **E6 最佳 pooling 公式**被 MC 否證;只保留「真實 $\tau\approx0.06$ 時 $\rho\approx1$ 幾乎最佳」。【TOY 模擬】
- **RB3 / RB3-V minimax 聚合**:閉式 $\omega^\circ=nAV^{-1}d/(1+nq)$(符號見 `rm_robustness/RB3V_CORRELATED_MINIMAX.md`);真實估計 body SD 0.418、tail 0.728、相關 0.109;尾段相對偏差 ≥ 1.5 時尾段權重為 0,R0-body 距最佳 ≤ 0.010%。【已證明(數學)】+【REAL GPU 實驗】(離線校準)
- **Huber 局部 credit**(H1):精確引理已測試;合成結果**資料不足**。
- 是否繼續:理論上支持 R0-body;CV 類方法需要離線估 $c^\star$,不推進為訓練方法。

---

## §13 Reward 反事實實驗

- **反事實編輯**(80 首 A0 × 13 種編輯;RM 整首 / 主體 24 s / 尾段 6 s / PQ):hum60_snr20 +0.261 / +0.007 / **+1.278** / +0.010;pink_snr20 +0.254 / +0.025 / +1.170 / **−1.003**;white_snr20 +0.271 / … / +1.157 / −1.057;repeat10 +0.296 / … / +1.427 / −0.092;lowpass4k −0.234 / … / −0.094 / −0.804;cut20_sil10 −1.094 / … / −2.720 / −0.379。→ RM 獎勵「尾段有聲音」,即使品質下降。【REAL GPU 實驗】(離線;`rm_robustness/results/RM_AMPLIFICATION_TABLES.md`)
- **訊號層**:A6 − A3 最後 1 秒相對音量 +38.5 / +39.0 dB;取消淡出比例 92.5 / 87.5%(A3 ≤ 2.5%)。【REAL GPU 實驗】
- **淡出細部剖面**(seed 46,5 秒窗、2.5 秒 hop;drop = (25–30 s 窗 − 主體平均)/ 主體跨曲 SD):

| 臂 | RM | PQ | CU | CE |
|---|---|---|---|---|
| A0 | −5.36 [−6.15, −4.62] | +0.16 [−0.14, +0.46] | −0.53 [−0.83, −0.23] | −2.31 [−2.73, −1.91] |
| A3 | −4.69 | +0.53 | +0.12 | −2.02 |
| A6 | −0.03 [−0.24, +0.18] | +0.18 | −0.01 | −0.26 |
| R0A6 | −5.53 | +0.49 | −0.19 | −2.65 |
| DMA6 | −3.89 | +0.48 | +0.30 | −1.55 |

RM 的尾段懲罰是**放大的**,不是完全錯的;R0-body 也拿掉了一部分與 CE 一致的訊號。【REAL GPU 實驗】
- **合成過度最佳化**(E3–E5):合成世界裡 A6 的真實品質都高於 A3,沒有重現「proxy 升、真品質降」。【TOY 模擬】
- 是否繼續:值得;新 RM 交付時先跑同一面板。

---

## §14 R0-body:定義與因果假說

### 14.1 定義(`rm_robustness/code/r0_body.py`)
$$\tilde r_{it}=\begin{cases}r_{it}, & t\le24\\[2pt] \bar r_{i,{\rm body}}=\frac1{24}\sum_{s\le24}r_{is}, & t>24\end{cases}\qquad(1\text{ 起算})$$
程式是 0 起算:`out[:, 24:] = rewards[:, :24].mean(-1, keepdim=True)`,即 bin 0–23 保留、bin 24–29 換成 0–23 的平均。在 reward 進入 credit 之前改寫,不改訓練檔。

### 14.2 性質(均勻 $q$、完整遮罩)
- 整首 reward = 主體平均:$R_i=\frac{24}{30}\bar r_{i,\rm body}+\frac{6}{30}\bar r_{i,\rm body}=\bar r_{i,\rm body}$。【已證明(數學)】
- A6 尾段局部 credit **恰為 0**:尾段 $\ell^0_{it}=0$,行平均為 0,且 $\sum_tq_t\,\overline{\ell^0_{\cdot t}}=\frac1G\sum_i(R_i-R_i)/\tilde\sigma=0$,列置中不改變尾段。尾段 frame 只保留全域權重 $w^g_i$。【已證明(數學)】
- 24 秒的切點是**看過 RM 偏差之後**選的(已揭露)。

### 14.3 因果假說
- H-loc:A6 的品質損失來自它把 credit 集中到 RM 有偏差的尾段。【理論假說】
- H-over / H-dir:損失來自更新過大 / 方向有害(§15 T3)。【理論假說】

### 14.4 2×2 factorial(seed 46;A3 / A6 × 原始 / R0-body)【REAL GPU 實驗】
- R0A6 − A6:PQ **+0.564 [+0.291, +0.827]**,CE +0.830,CU +0.924,PC −0.603,主體 RM +0.478,多樣性 +0.122($p=0.004$)。
- R0A6 − A3:PQ +0.087 [−0.038, +0.227];A6 − A3:PQ −0.477 [−0.711, −0.240];R0A3 − A3:+0.040。
- 交互作用 $I(\mathrm{PQ})$ **+0.523 [+0.301, +0.751]**(跨 job;同 job 內 +0.523 [+0.293, +0.746]);考慮 seed 變異($\tau^2=0.0125$)後 +0.52 [+0.21, +0.84]。
- R0A6 − A0:PQ +0.09 [−0.04, +0.24],RM +0.41;最後一窗 PQ +0.19 [+0.03, +0.38]。
- **混淆 F8**:R0A6 的 final-20 reference deviation 只有 A6 的 0.128 倍($1.06\times10^{-3}$ 對 $8.28\times10^{-3}$),效果與「位移變小」分不開。
- 正式驗收需要 seed 42(未做)。

### 14.5 是否繼續
值得(目前最有希望的方向),但須補 seed 42 並與位移匹配的對照比較。

---

## §15 全域 reference deviation

### 15.1 定義(`objective.py`)
$$D=\frac1B\sum_b\frac{\sum_{f,c}m_{bf}(v_\theta-v_{\rm ref})^2_{bfc}}{C\sum_fm_{bf}},\qquad \mathcal L=\mathcal L_{\rm policy}+c\,D,\ c=10^{-4}.$$
不是 KL、不是參數距離,是速度場均方差;on-policy 量測下限約 $1.7\times10^{-4}$。兩種量:on-policy(訓練紀錄)與 $D_{\rm fixed}$(128 個固定狀態 = 8 prompt × 2 個 A0 rollout × 8 個 timestep),log 的 Spearman 0.969。【REAL GPU 實驗】

### 15.2 數字【REAL GPU 實驗】
- final-20(2560):A3 $8.7\times10^{-4}$、A6_perm $4.8\times10^{-4}$、A6 $9.6\times10^{-3}$($5.8\times10^{-3}$–$1.7\times10^{-2}$)。
- 固定狀態 A6/A3 幾何平均 **9.72 [8.70, 10.89]**(19 配對 seed;on-policy 10.70 [8.97, 12.83])。這是**偏離比,不是梯度比**(梯度比 2.08×)。
- A7 崩潰時第 320 次更新附近 0.055(單點)/ 區塊平均 0.014;控制器穩定性門檻 0.05。
- 程式註解「健康 run 低於 0.005」**不成立**:通過 guard 的標準 A6 為 $5.8\times10^{-3}$–$1.7\times10^{-2}$。
- 與品質(n = 10,相關):PQ ~ log G 為 −0.49($p=0.15$),拿掉 A6 後 +0.54;DDPO 的 G = $5.3\times10^{-3}$ 但 PQ 最高 → 高全域偏離本身不對應低品質。【理論假說】(相關)

### 15.3 T3 位移匹配(seed 46)【REAL GPU 實驗】
- DMA6(lr $4.9\times10^{-6}=10^{-5}\times311/630$):final-20 $7.83\times10^{-4}$ = 1.02ε(匹配成功);PQ − A3 **−0.081 [−0.126, −0.036]**;PQ − A6 +0.396 [+0.139, +0.652](救回 83%);取消淡出 88% → 12%。H-over(ΔPQ ≥ −0.05 且下界 > −0.15)與 H-dir(ΔPQ < −0.10 且上界 < 0)**都不成立 → 不確定**。
- PDA6:0.32ε,匹配失敗(§19、§20)。
- 揭露:`t3_analysis.py` 寫於資料部分可見之後。seed 42 的 T3:**資料不足**。

### 15.4 是否繼續
全域約束管得住大小、管不住形狀(§16 命題 4);值得作為控制變數,不作為最終方法。

---

## §16 時間偏離分布

### 16.1 定義
$D_t$ = 第 $t$ 秒在固定狀態上的 $(v_\theta-v_{\rm ref})^2$ 平均;$p_t=D_t/\sum_sD_s$;$T_5=\sum_{t>25}p_t$(均勻 1/6);$S_{pr}=1/\sum p_t^2$;Rényi $S_q=e^{H_q}$;冪平均 $M_q=(\frac1T\sum D_t^q)^{1/q}$;$\mathrm{CVaR}_k$ = 前 $k$ 大的平均。偏度:**資料不足**(來源未計算)。

### 16.2 數學
- 命題 1:$G\le M_q\le M_{q'}\le\max_tD_t\le TG$,$\mathrm{CVaR}_k\le\frac TkG$。全域約束下單秒偏離最多可達 30ε。【已證明(數學)】
- 命題 2:$M_q=G(T/S_q)^{1-1/q}$,所以 $M_2=G\sqrt{T/S_{pr}}$(68 個 checkpoint ≤ $3\times10^{-16}$)。【已證明(數學)】
- 命題 3:$\partial\,\mathrm{KL}(p\Vert u)/\partial D_t=(\log p_t+H)/S$,不單調 → 純集中度正則不能當 trust region。【已證明(數學)】
- 命題 4:二次模型下全域懲罰的最小點 $\delta^\star(c)=H^{-1}g/(2c)$,$p_t$ 與 $c$ 無關。限制:實測形狀強烈依賴位移大小(lr $2.5\times10^{-6}$ 的 A6 $T_5=0.34$,與 A3 相同)。【已證明(數學)】(只到平衡點)

### 16.3 真實結果【REAL GPU 實驗】
| 家族 | n | $T_5$ | $S_{pr}$(秒) | G |
|---|---|---|---|---|
| A3 | 19 | 0.346 [0.324, 0.368] | 21.5 | $7.1\times10^{-4}$ |
| A6 | 20 | **0.735 [0.725, 0.744]** | 7.65 | $6.7\times10^{-3}$ |
| A6_perm | 17 | 0.311 [0.293, 0.332] | 24.6 | $4.1\times10^{-4}$ |
| DDPO A1(單點) | 1 | 0.168 | 29.7 | $5.3\times10^{-3}$ |
| R0A6 s46(單點) | 1 | 0.130 | 29.3 | $1.3\times10^{-3}$ |

- A6 − A3 配對 $\Delta T_5$ +0.390 [+0.371, +0.411];兩個 seed 分布不重疊。
- A6 − A3 的**超額**偏離有 78.2% [77.3, 79.1] 在最後 5 秒(這與 A6 自身的 $T_5=0.735$ 是不同的量)。
- 集中隨訓練累積:第 320 次更新時 A6 $T_5$ 已 0.54–0.58。
- PQ ~ $T_5$ Spearman −0.77($p=0.013$,n = 10);低品質三點都是已訓練的 A6,與取消淡出共線。【理論假說】(相關)

### 16.4 是否繼續
值得:集中度量測穩健;下一步是直接約束形狀(§17)。

---

## §17 M2 時間信任域(推導與實作)

### 17.1 問題
全域約束 $G\le\varepsilon$ 不改時間形狀(命題 4),A6 的偏離仍集中在尾段。

### 17.2 推導
**可分離模型(命題 C)。** 第 $t$ 秒位移 $\delta_t$,$D_t=\delta_t^\top H_t\delta_t$,一階增益 $g_t^\top\delta_t$。最佳方向 $\delta_t\propto H_t^{-1}g_t$ 給出增益 $\sqrt{q_tD_t}$,$q_t=g_t^\top H_t^{-1}g_t$。解
$$\max\sum_t\sqrt{q_tD_t}\ \ \text{s.t.}\ \ M_p(D)=\Big(\sum_ta_tD_t^p\Big)^{1/p}\le\varepsilon .$$
Lagrange 條件 $\tfrac12\sqrt{q_t}D_t^{-1/2}=\nu\,p\,a_tD_t^{p-1}$,得 $D_t\propto(q_t/a_t^2)^{1/(2p-1)}$;均勻 $a_t$ 時 $D_t\propto q_t^{1/(2p-1)}$。$p=1$(全域):$D_t\propto q_t$;$p=2$:$D_t\propto q_t^{1/3}$;$p\to\infty$:均勻。【已證明(數學)】(模型下)

**同全域偏離下的效率。** 兩個解都正規化到相同的全域 $G$(控制器追的是未加權 $G$):
$$\frac{J_{M_2}}{J_G}=\frac{\sum_tq_t^{2/3}}{\sqrt{\sum_tq_t^{1/3}\sum_tq_t}}\le1\quad(\text{Cauchy–Schwarz}).$$
M2 犧牲一階增益,把偏離從尾段重新分配到主體。【已證明(數學)】

**完全耦合反例(命題 D)。** $H_t=h_tH$(所有秒共用一個參數方向)時,形狀固定為 $p_t\propto h_t$,M2 與全域懲罰相同。【已證明(數學)】

**梯度等價(命題 B)。** $M_p$ 是 1 次齊次,Euler:$\sum_tD_t\partial M_p/\partial D_t=M_p$;
$$\frac{\partial M_p}{\partial D_t}=a_t\rho_t,\qquad \rho_t=\Big(\frac{D_t}{M_p(D)}\Big)^{p-1}.$$
所以在 $D=\bar D$ 處,$c\,M_p(D)$ 的梯度等於 $c\sum_ta_t\rho_t(\bar D)D_t$ 的梯度(常數項由 Euler 消去)。$\bar D$ 是 detach 的滑動平均,偏差 $O(1/n)$,滯後 ≤ 視窗長度。$p=2$ 時 $0\le\rho_t\le1/\sqrt{a_t}\approx5.5$,$\sum_ta_t\rho_t=G/M_2\le1$:**重新分配,不是加強**。恆等式 $M_2=G\sqrt{\sum_t\pi_t^2/a_t}$,$\pi_t=a_tD_t/G$。【已證明(數學)】

### 17.3 實作的損失(私有 repo,`<private>/ttr_train.py`)
$$\mathcal L=\mathcal L_{\rm NFT}+c_{\min}D+(c-c_{\min})\sum_ta_t\rho_tD_t,\qquad \rho_t=\big(\bar D_t/M_p(\bar D)\big)^{p-1},\qquad M_p=\Big(\sum_ta_t\bar D_t^p\Big)^{1/p}.$$
- $a_t=1/30$ **精確**(由執行紀錄核對:每秒 400 個元素、共 12000 個)。
- $\bar D_t$:最近若干次更新的逐秒剖面平均(detach);剖面全為 0 時 $\rho\equiv1$。
- 只有 $c>c_{\min}$ 時加入塑形項;`nft_loss` 以 $c_{\min}$ 呼叫。
- **PD3A6:$p=1$**($\rho\equiv1$,等於全域懲罰 + v3 控制器);**M23A6:$p=2$**。兩格用同一個控制器、追同一個未加權全域偏離 → 依設計匹配。
- 命題 A:$c=c_{\min}$ 時與正式訓練器逐位元相同;$\rho\equiv1$ 時等於 PDA6(相對誤差 ≤ $10^{-6}$)。【已證明(數學)】+ 程式測試

### 17.4 預測與預先登記
- 代理預測(以未約束剖面當 $p=1$ 穩態,$q_t\propto D_t$):seed 46 第 320 次更新代理 $T_5$ 0.575 → 0.272,$J/J_G=0.94$,主體增益 ×1.31(較可信);A6 20 seed 代理 0.735 → 0.324,主體增益 ×1.60。【理論假說】
- 前置條件:C1 final-20 偏離 ∈ [0.5ε, 2ε];C2 兩格全域偏離比 ∈ [1/1.3, 1.3];C3 A3 / A6 再生成 24/24 逐位元一致。
- H1 判讀:$\Delta T_5\le-0.08$ 且 CI < 0 為「降低」;$\lvert\Delta T_5\rvert<0.04$ 且 CI ⊂ (−0.1, 0.1) 為「無效」。H3 品質:ΔPQ ≥ +0.10 且 CLAP/MuQ ≥ −0.01、CE/CU ≥ −0.10 為「較好」;ΔPQ ≤ −0.10 或 CLAP/MuQ ≤ −0.02 為「較差」。決策規則 5 轉向 CVaR5。獨立 Claude 審查:ADOPT(6 個 MINOR)。

### 17.5 結果
PD3A6 / M23A6 正在跑:**資料不足**(撰寫中,今晚補完)。

---

## §18 CVaR 與其他候選約束

| 類型 | 約束 | 乘子數 | 每秒係數 $c_t$ |
|---|---|---|---|
| (G) 全域 | $G\le\varepsilon$ | 1 | $\lambda/T$ |
| (P) 分區 | 區塊平均 ≤ $\varepsilon_k$ | K | $\lambda_{k(t)}/\lvert B_{k(t)}\rvert$ |
| (T) 逐秒 | $D_t\le\varepsilon_t$ | 30 | $\lambda_t$ |
| (R) 集中度正則 | $+\mu\,\Omega(p)$ | 0–1 | $\mu\,\partial\Omega/\partial D_t$ |
| (Q) 冪平均 / CVaR | $M_q\le\varepsilon$ 或 $\mathrm{CVaR}_k\le\varepsilon$ | 1 | $\frac\lambda T(D_t/M_q)^{q-1}$;CVaR 為 $\lambda/k$ × 1[t 在前 k 大] |

- CVaR5 的穩態為封頂形式 $D_t=\min(q_t/(4\lambda^2),\tau)$,不可微(前 k 集合會切換)(命題 F)。【已證明(數學)】(模型下)
- 估計雜訊:逐秒 SE 約為全域的 $\sqrt T\approx5.5$ 倍;max 的 plug-in 偏高(上界 $\sigma\sqrt{2\log T}=2.61\sigma$)。(T) 需 30 個耦合控制器,不建議;(R) 不單調,不建議。【理論假說】
- 各泛函與 PQ 的 Spearman(n = 10):G −0.49、$M_2$ −0.50、CVaR5 −0.60、max −0.66;拿掉 A6 後符號改變;ρ(max) − ρ(G) 區間 [−0.62, 0.00] → 差異在雜訊內。【REAL GPU 實驗】(相關)
- CVaR 的 GPU 實驗:**本專案未探索**(只有設計)。

---

## §19 自適應正則控制器(v1 / v2 / v3)

**v1 / v2(`dual_reference`,用於 PDA6)。**
$$\hat D_u=\text{最近 10 次更新的平均},\qquad c\leftarrow\mathrm{clip}\Big(c\cdot\exp\big(k\,\mathrm{clip}(\hat D_u/\varepsilon-1,-\delta,\delta)\big),c_{\min},c_{\max}\Big),$$
$k=1$、$\delta=0.2$、$c_{\min}=c_{\rm init}=10^{-4}$、$c_{\max}=10^4$;ε 為 A3 對照的 final-20(seed 42 $1.5\times10^{-3}$,seed 46 $7.7\times10^{-4}$)。v2 加 anti-windup:視窗平均與最新值落在 ε 兩側時 $c$ 不動。【已證明(數學)】(程式轉寫;重播 400 組隨機序列完全一致)

**PDA6(v2,seed 46)軌跡**【REAL GPU 實驗】:第 287 次更新啟動;第 390–408 次 $c$ 從 15 升到 138;$c\approx50$–90 時 $D$ 才下降;之後每次 ×0.82($=e^{-0.2}$),第 483 次回到 $c_{\min}$;之後 150 次 $D$ 停在約 $2\times10^{-4}$(同期 A6 從 $2.9\times10^{-3}$ 長到 $1.5\times10^{-2}$)。final-20 $2.45\times10^{-4}$ = 0.32ε → 匹配失敗。PDA6 − A3:PQ −0.012 [−0.131, +0.107],RM −0.198 [−0.241, −0.157];主體 RM 增益只有 A3 的約 40%。失效模式:過衝後凍結(§20)。

**v3(用於 PD3A6 / M23A6)。** 啟動前 $c=c_{\min}$;$\hat D$ 首次超過 ε 時 $c\leftarrow\max(c,c_{\rm act})$,之後永遠啟動;啟動後 $e=\mathrm{clip}(\hat D/\varepsilon-1,\pm\delta)$,若最新 $D_u$ 與 $\hat D$ 在 ε 兩側則 $e=0$;$c\leftarrow\mathrm{clip}(c\,e^{ke},c_{\min},c_{\max})$。$c_{\min}=10^{-4}$、$c_{\rm act}=3$、$\delta=0.05$、$c_{\max}=100$、視窗 10、$k=1$。
- 以約 15 次更新的量測滯後估計,過衝上限 $e^{0.75}\approx2.1$(v2 約 $e^3\approx20$)。
- 由 $c_{\rm act}$ 衰減回 $c_{\min}$ 至少 $\ln(3/10^{-4})/0.05\approx206$ 次;由 $c_{\max}$ 約 276 次。【已證明(數學)】
- v3 的重播:未完成;真實結果**資料不足**(撰寫中,今晚補完)。

---

## §20 AdamW 二階矩膨脹與恢復

### 20.1 模型與推導
$v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$,$\hat v_t=v_t/(1-\beta_2^t)$,$\beta_2=0.999$。平穩基線 $\mathbb E g^2=\sigma^2$ 時 $v^{\rm base}_t=\sigma^2(1-\beta_2^t)$。把尖峰期(更新 $s\in$ 380–420)的超額集中在 $s_1$:
$$v^{\rm spike}_t\approx v^{\rm base}_t+A\sigma^2\beta_2^{t-s_1},\qquad A=(1-\beta_2)E,\qquad E=\sum_{s\in\rm spike}\Big(\frac{g_s^2}{\sigma^2}-1\Big).$$
膨脹因子與有效步長:
$$F(t)=\frac{\hat v^{\rm spike}_t}{\hat v^{\rm base}_t}=1+\frac{A\,\beta_2^{\,t-s_1}}{1-\beta_2^{\,t}},\qquad \text{步長倍數}\approx1/\sqrt{F(t)} .$$
恢復到 $\sqrt F=\rho$ 的時間是方程
$$A\,\beta_2^{\,t-s_1}=(\rho^2-1)\,(1-\beta_2^{\,t})$$
的**精確根**(沒有閉式;忽略 $1-\beta_2^t$ 的閉式 $s_1+739$ 是錯的)。【已證明(數學)】(模型下:平穩基線、尖峰集中於一點)

### 20.2 代入 PDA6(seed 46)
- 基線 $b^2=3.95\times10^{-4}$(更新 201–287),$E=6283$,$A=6.28$。
- $F(640)\approx$ **11.2–11.7**($s_1=380/400/420$),步長倍數 0.29–0.30。
- $\sqrt F=2$ 在第 **1401 / 1416 / 1432** 次更新,約為尖峰後 **1010** 次(不是 739);$\sqrt F=1.5$ 在 2121 / 2139 / 2157。
- Monte Carlo:$F(640)=11.45$,$\sqrt F=2$ 在 1417、1.5 在 2139。【TOY 模擬】
- 模型預測 PDA6 / A3 步長 0.34,實測 0.33。【理論假說】(模型對實測)

### 20.3 真實量測【REAL GPU 實驗】
- 梯度範數(裁剪前,但 max 1.0 的裁剪從未觸發):PDA6 第 380–420 次平均 0.156(峰值 0.78),平常 0.015–0.02。
- 第 640 步:rms$(\hat m/(\sqrt{\hat v}+\epsilon))$ PDA6 0.091、A3 0.276、A6 0.578;$\sqrt{\text{mean }\hat v}$ PDA6 / A3 = 5.0。注意:「5.01 對 5.0」是**恆等式**(紀錄與 checkpoint 一致),不是機制驗證;比值依賴基準(PDA6 / A6 1.56、PDA6 / DMA6 3.50)。
- 第 640 步的 $\sum\hat v$ 有 91.5% 來自更新 380–420。

### 20.4 文獻
Bai et al., ICML 2026(PMLR 306),"Adaptive Preconditioners Trigger Loss Spikes in Adam":方向相反(他們是 $v$ 衰減使步長變大而引發 loss spike;我們是梯度尖峰使 $v$ 膨脹而步長縮小、策略凍結)。**只讀過摘要。**

### 20.5 限制與是否繼續
- 單 seed、單一事件;尖峰集中於一點是近似。
- 這解釋了 PDA6 為何約束解除後仍凍結,也是 v3 把 $\delta$ 降到 0.05、$c_{\max}$ 降到 100 的原因。值得在 v3 結果出來後檢查假說 H-A(膨脹重現:$\sqrt{\text{mean }\hat v}$ / A6 代理 > 2 且 rms < 0.15)與 H-B(長期低於 ε 或凍結重現)。

---

## 附錄:來源之間的矛盾

1. rm_ab 準確率 0.6988 / 0.703 / 0.71(差在是否含系統偏移與四捨五入)。
2. advantage 標準差:早期 DDPO 用無偏(ddof = 1),TNFT 用母體(ddof = 0)。
3. A7 在第 320 次更新的偏離:0.014(80 次更新區塊平均)對 0.055(單點)。
4. 訓練程式註解「健康 run < 0.005」與通過 guard 的 A6($5.8\times10^{-3}$–$1.7\times10^{-2}$)衝突。
5. R0-body「$t\le24$」只在 1 起算成立;程式 0 起算為 bin 0–23。
6. 「78%」(A6 − A3 超額)與「74%」(A6 自身 $T_5$)是不同的量。
7. 「9.7 倍」是偏離比,梯度範數比是 2.08 倍。
8. PDA6 的 $c$ 峰值 138(T3 中間報告)對 141(TTR 方法文件);啟動時點預測 290、實際 287。
9. 尾段視窗 5 秒($T_5$)與 6 秒(RM tail、R0-body)不一致。
10. FINE_PROFILE 文字寫「比任何 Audiobox 軸大 2–30 倍」,但 A0 的 PC drop −4.09 只小 1.3 倍;「每窗 PQ 低 0.3–0.4」實際為 0.13–0.46。
11. R0-body 被一份文件歸為 credit 端修正,另一份(RB5 v1.1)歸為 reward 端。
12. 「一般不存在 UMVUE」已降為猜想,但部分舊文字仍照舊寫;E9 最壞偏差正文與勘誤不同。
13. Adam 恢復時間:舊閉式 739 次已被精確根(約 1010 次)取代。
14. D1(n = 6)已作廢,與 D1-ext(n = 38)方向相反的 P4 / P8 只以 D1-ext 為準。
