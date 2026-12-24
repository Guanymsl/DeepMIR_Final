# Reward hacking 的 noise-level 分解:推導、數值檢查、可否證預測與要補的實驗

日期:2026-12-23。作者:Claude(盲聽對話)。**狀態:推導已用玩具模型做數值檢查(`verify_theory.py`,4 項全過),沒有獨立審查,也還沒有用 ACE-Step 的資料檢驗任何一條預測。** 玩具模型不是 ACE-Step 的證據。

與既有筆記的關係:`expr4_math_wt/notes/math_analysis_20261222/MATH_RESULTS.md` 的 M2(Stein 方向)、M3(1/c 定律)、M6(tilt 一階效應 = Cov)已經有參數空間與整體分佈的版本。本文新增的是**函數空間、逐 noise level** 的版本(T1–T4),它把那三條接成一條式子,並給出既有筆記沒有的三個預測(P2、P3、P4)。Q1-5 裡「hack 是粗尺度、由高噪音步決定」原本標為假說,T3 給了它的推導。

標記:【定理】有證明並有數值檢查;【近似】註明條件;【實證】引用既有數字;【預測】尚未檢驗。

## 0. 設定

Rectified flow:$x_t=(1-t)x_0+t\varepsilon$,$t=1$ 是純噪音。最佳速度場 $v(x_t,t)=(x_t-\mathbb E[x_0\mid x_t])/t$。Base 的樣本分佈記為 $p_0$,reward 為 $R(x_0)$。

實際的 NFT loss(`temporal_nft/tnft/objective.py:9`),$\beta=1$、adv_clip $=5$、$\lambda=$ adv_clip$/\beta$:

$$\mathcal L=\lambda\,\Big[w\frac{\lVert \hat x_0^{+}-x_0\rVert^2}{d^{+}}+(1-w)\frac{\lVert \hat x_0^{-}-x_0\rVert^2}{d^{-}}\Big]+c_{\rm ref}\lVert v_\theta-v_{\rm ref}\rVert^2,\qquad w=\tfrac12+\frac{\mathrm{clip}(A,\pm5)}{2\cdot\text{adv\_clip}}$$

其中 $\hat x_0^{\pm}=x_t-tv^{\pm}$,$v^{+}=v_{\rm old}+\beta(v_\theta-v_{\rm old})$,$v^{-}=v_{\rm old}-\beta(v_\theta-v_{\rm old})$,$d^{\pm}$ 是每個樣本 $\lvert\hat x_0^{\pm}-x_0\rvert$ 的平均(detached),$A=(R-\bar R)/\sigma_R$。

## T1【定理】Reward tilt 在每個 noise level 的速度改變量 = 後驗共變異

令 $p_\tau(x_0)\propto p_0(x_0)e^{R(x_0)/\tau}$(KL 正則化 policy improvement 的目標)。因為前向 kernel 不變,

$$\mathbb E_\tau[x_0\mid x_t]=\frac{\mathbb E_0[x_0e^{R/\tau}\mid x_t]}{\mathbb E_0[e^{R/\tau}\mid x_t]}\;\Rightarrow\;\Delta v(x_t,t)=-\frac{1}{\tau\,t}\,\mathrm{Cov}_{0}\big(x_0,R(x_0)\mid x_t\big)+O(\tau^{-2}).$$

不需要高斯假設,也不需要 $R$ 線性。**含義:任何實作這個目標的演算法,在 noise level $t$ 能學到的 reward 訊號,就是「看到 $x_t$ 之後還沒被決定的那部分 $x_0$」與 reward 的共變異。** 演算法的差別只在估計這個量的雜訊(M1.2),不在它的期望方向。

數值檢查 V1:非高斯混合 base、倒 U 形 reward,有限差分對共變異的最大相對誤差 $2.5\times10^{-9}$。

## T2【定理(高維近似)】帶 reference 的 NFT 穩態:$c_{\rm ref}$ 是唯一的溫度

對 $v_\theta$ 逐點求極值,取穩態 $v_{\rm old}=v_\theta$、資料為 on-policy($\mathbb E[u\mid x_t]=v_{\rm old}$,$u=(x_t-x_0)/t$)。高維時 $d^{\pm}\to t\,a_t$,$a_t=\mathbb E\lvert u-v_{\rm old}\rvert$(逐維平均絕對殘差)。得

$$\boxed{\,v^*_\theta-v_{\rm ref}=-\frac{1}{c_{\rm ref}\,a_t}\,\mathrm{Cov}\big(A,\,x_0\mid x_t\big)\,}$$

- $\beta$ 與 adv_clip **完全消掉**($\lambda\beta=$ adv_clip,$w$ 的斜率是 $1/(2\,$adv_clip$)$):只要 clip 不 bind,穩態只由 $c_{\rm ref}$ 決定。它們只影響到達穩態的速度。
- 對照 T1:NFT 穩態是一個 **inverse temperature 隨 noise level 變的 tilt**,$1/\tau(t)=t/(c_{\rm ref}\,\sigma_R\,a_t)$。背景模態變異為 1 時 $a_t=\sqrt{2/\pi}/\sqrt{t^2+(1-t)^2}$,所以 $t=.92$ 的 tilt 強度是 $t=.14$ 的約 7 倍。**NFT 的 $x_0$ 空間正規化 loss 本身就偏向高噪音(粗尺度)。**
- 這是 M3「$\Delta R\propto1/c$」的函數空間版本,並且把前置因子寫出來了。
- 條件:一階(位移小)、高維(正規化項集中)、clip 不 bind、LoRA 能表示這個改變量。弱 reference($c\le0.1$)不在穩態區,位移由步數決定(M3 的自由漂移區),但函數空間的梯度方向與穩態相同。

數值檢查 V3:128 維高斯、線性 reward、實際 loss 形式(含 detached L1 正規化),不動點解與上式差 1–2%($t=.14$ 的 7–11% 是 MC 雜訊,該處位移只有 $10^{-3}$);$c\cdot e^*$ 在 $c=10$ 與 $c=30$ 之間的比值 0.98–1.03($t\ge.38$)。

## T3【定理(高斯模態)】Hack 移動率核與它的峰值 noise level

若 $p_0$ 沿模態 $i$ 的變異為 $s_i^2$,後驗變異為 $v_i(t)=\dfrac{s_i^2t^2}{t^2+(1-t)^2s_i^2}$,且 $\mathrm{Cov}(x_0,R\mid x_t)=\Sigma_t\,\mathbb E[\nabla R\mid x_t]$(Stein)。因此模態 $i$ 在 noise level $t$ 的速度改變量正比於

$$\text{tilt:}\;\;\frac{v_i(t)}{t}\,r_i,\qquad\text{NFT 穩態:}\;\;\frac{v_i(t)}{a_t}\,r_i,\qquad r_i=\partial_iR.$$

- $v_i(t)/t$ 的峰值在 $t_i^*=s_i/\sqrt{1+s_i^2}$:**變異大的模態(整體音色、頻譜傾斜、響度)在高噪音學到,變異小的模態(細節)在低噪音學到。**
- 高噪音時 $v_i\to s_i^2$:位移 $\propto s_i^2r_i$,即「RM 敏感度 × generator 在該方向的變異」。這是 M6「漂移 $=\kappa v/\beta$」的逐 noise level 版本。

數值檢查 V2:後驗變異 MC 誤差 0.5%;峰值位置誤差 $2\times10^{-6}$。

【實證,事後對照,不是檢驗】NFT 的 fixed-bank 漂移有 84–88% 在 $t=.92$(四個 grid 點,三個 seed)。用 $[v_i(t)/a_t]^2$ 算四點中 $t=.92$ 的比例:

| 模態變異 $s^2$ | 1 | 2 | 3 | 4 | 5 | 7 | 10 |
|---|---|---|---|---|---|---|---|
| NFT 穩態式 | .69 | .77 | .82 | .86 | .88 | .92 | .95 |
| 純 tilt | .37 | .50 | .59 | .65 | .71 | .78 | .85 |

實測落在 $s^2\approx3.5$–5。兩點要老實講:(1) 普通模態($s^2=1$)也有 69%,所以這個比例**鑑別力弱**,集中在高噪音主要是 NFT loss 的通性;(2) $s^2$ 是從同一個數字反推的,要成為檢驗必須另外量(見 P2)。

## T4【定理(高斯、ODE 取樣)】只更新 $t\le t_c$ 時,各模態被壓抑的倍率

若只在 $t\le t_c$ 使用 tilt 後的速度場、$t>t_c$ 維持 Base,ODE 取樣下模態 $i$ 的平均位移是完整 tilt 的

$$\phi_i(t_c)=1-\frac{q_i}{\sqrt{1+q_i^2}},\qquad q_i=\frac{(1-t_c)\,s_i}{t_c}.$$

| $t_c$ | $s^2=0.1$ | $s^2=1$ | $s^2=10$ |
|---|---|---|---|
| 0.8 | .92 | .76 | .38 |
| 0.6 | .79 | .45 | .10 |
| 0.4 | .57 | .17 | .02 |

**含義:把訓練限制在 $t\le0.6$,會把高變異模態的 hack 壓到 10%,同時保留低變異模態 45–79% 的 reward 學習。** 這是從理論導出的「改方向」方法,和失敗的 LAG、FOA 不同:它不需要事先知道 hack 是哪個特徵。

數值檢查 V4:RK4 積分與上式最大絕對誤差 $10^{-5}$。注意:我原本以為這等於「條件 tilt」$t_c^2/(t_c^2+(1-t_c)^2s^2)$,數值檢查顯示不是(那是 SDE 取樣的情形);ODE 的壓抑更強。

## T5【定理(一階)+ 推論】選擇與外推的分解

$\Delta\mathbb E[Q]=\mathrm{Cov}_0(Q,R)/\tau$:只要 RM 在 Base 樣本內與真品質 $Q$ 正相關,**支撐集內的 tilt 一階不會 hack**。所以 hack 只能來自兩處:(a) 參數化後的移動率加權(T3:便宜的高變異方向被放大,細節方向被壓掉);(b) 位移大到離開 Base 支撐集,RM 在那裡沒被校準(M3 對低通截止頻率是倒 U)。Best-of-$n$ 選擇是支撐集內 tilt 的 $\tau\to0$ 極限,所以「同樣的 ΔM3 下,選擇 vs RL」可以把這兩處分開。

## 可否證預測

| 編號 | 預測 | 否證條件 | 需要 |
|---|---|---|---|
| P1 | 同 ΔM3 下,Base 的 best-of-32(按 M3 選)與 NFT 在 14 個特徵上位移**同號**;best-of-32 的 FAD/KL-PaSST 不過 gate 的失敗幅度遠小於 NFT。選擇時不動的特徵(end fade、envelope)若在 NFT 動了,就不是 reward 造成的 | 選擇組的 FAD 損失 ≥ NFT 的一半;或變暗方向不同號 | CPU,既有 32 支池 |
| P2 | Base latent 沿 hack 方向(NFT 與 Base 的 latent 均值差)的變異,是逐維平均變異的 3.5–5 倍 | 比值 < 2 或 > 10 | CPU,既有 latent |
| P3 | 分支稽核量到的 $\mathrm{Cov}(A,f_k\mid x_t)/a_t$ 在四個 noise level 的分佈,預測 NFT 各特徵位移的符號與排序(14 個特徵,Spearman > 0.6);並預測每個 RM 的 hack 方向,在訓練之前 | 排序相關 < 0.3,或主要特徵符號錯 | GPU 推論,不訓練 |
| P4 | 只訓練 $t\le0.6$ 的 NFT:每單位 ΔM3 的變暗(Hz)降到對照組的 0.2–0.5 倍;只訓練 $t>0.6$ 的鏡像組保留 ≥ 0.8 倍 | 截斷組斜率 > 0.7 倍,或鏡像組 < 0.5 倍 | 訓練,小 |
| P5 | $c_{\rm ref}\ge0.3$ 且訓練夠長時,改 $\beta$(1 → 0.5)不改變 ΔM3 與特徵位移,只改變速度 | u600 時 ΔM3 差 > 30% 且 CI 不重疊 | 訓練,小 |
| P6 | 把 DDPO 調到與 NFT 相同的 ΔM3,每單位 ΔM3 的特徵位移斜率與 NFT 同號、同量級(T1:期望方向與演算法無關) | 斜率反號,或差 3 倍以上 | 先查既有 XM DDPO 資料 |

P4 的區間用了 $s^2\approx4.5$ 對 $s^2\le1$ 的 $\phi$ 比值(0.18/0.45);P3 做完後可以換成無自由參數的數字,**P4 的預註冊應該寫在 P3 結果之後、P4 訓練之前**。

## 要補的實驗(依成本)

**不用 GPU(叢集既有資料,唯讀):**
- C1(P1):best-of-32 選出的 clip 算 FAD、KL-PaSST、CLAP、14 特徵,對 Base 與 NFT s43/s44 同 ΔM3 比較。既有結果只有 CLAP(同 M3 下 NFT 低 0.10–0.11)和「選擇偏暗、不影響 end fade」。
- C2(P2):Base 與 NFT 的 D100 latent 均值差方向上的 Base 變異。
- C3(P6):XM DDPO 的 ΔM3 與特徵位移斜率。

**GPU 推論,不訓練(約 1–2 GPU 小時):**
- G1(P3)**分支稽核**:30 個 prompt × 4 個 noise level × 8 條分支。固定 $x_t$,用既有的 Flow-SDE 取樣器補完,量 $\mathbb E[\mathrm{Var}(R\mid x_t)]/\mathrm{Var}(R)$(reward 在各 noise level 還剩多少變異)與 $\mathrm{Cov}(A,f_k\mid x_t)$。對 M3、Audiobox、TuneJury 各做一次(同一批音檔重新評分即可)。這同時回答「截斷到 $t_c$ 還剩多少 reward 可學」。

**訓練(NFT 一個 run 約 38 分鐘):**
- E1(P4)截斷 NFT 與鏡像組,對照用 W29 既有的 $c_{\rm ref}=0.3$ plain NFT(s42:ΔM3 +0.61、centroid −470 Hz)。s42 各 1 run,gate 過了才補 s43/s44。約 2–6 GPU 小時含評估。
- E2 第二、三個 RM 用同一 recipe 各 3 seeds(上一輪已建議);有了 G1,這一項變成「訓練前先預測、訓練後對答案」。約 6–8 GPU 小時。
- E3(P5)$\beta=0.5$、$c_{\rm ref}=1$、u600,1 run。可省。

## 這份推導不能宣稱的事

- 沒有任何一條預測用 ACE-Step 的資料驗過。84–88% 的對照是事後、帶一個反推參數。
- T2–T4 假設 LoRA 能表示逐點的速度改變,且各 noise level 互不干擾;實際上一組 LoRA 參數共用所有 $t$,Adam 會把每個座標的步長拉平(M4)。
- T3、T4 的閉式是高斯模態;一般情形要用 G1 直接量共變異。
- 新穎性沒有查文獻。我記得的相近工作:只對最後幾步反傳的 DRaFT-K、AlignProp;按 timestep 分配訊號的 GRPO 變體;diffusion 由粗到細的頻譜觀點;Gao et al. 2023 比較 best-of-$n$ 與 RL 的過度最佳化。投稿前要確認「後驗共變異 → hack 移動率 → 訓練前稽核」這條線沒有人做過。
- 如果 E1 失敗(截斷後學不到 reward,或仍然損壞),論文仍然是負面結果;G1 會說明原因(reward 的變異都在粗尺度),但那不是一個有效的方法。
