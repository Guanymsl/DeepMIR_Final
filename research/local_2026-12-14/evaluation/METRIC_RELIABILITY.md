# METRIC_RELIABILITY(評估指標的統計可靠性,2026-12-14)

**狀態:理論與合成驗證已完成;真實 embedding 的部分已填入 §9(2026-12-14 15:30)。**

標示規則:
- **[SYNTHETIC]** 是高斯 Monte Carlo(`eval_std/mc_reliability.py` → `results/mc_reliability.json`,`default_rng(1)`)。
- **[REAL]** 是本機真實 embedding。
- **[DERIVED]** 是推導,沒有經過模擬驗證。

本文件**不修改任何標準指標定義**,所有修正版一律與標準版並列報告。
沒有真實音樂 reference 的 FD/KID 一律稱為「漂移(drift)」,不稱 FAD,也不代表音樂品質。

## 0. 記號

$x_1..x_{n_x}\sim P=\mathcal N(\mu_x,\Sigma_x)$,$y_1..y_{n_y}\sim Q=\mathcal N(\mu_y,\Sigma_y)$,維度 $d$。

$$\mathrm{FD}=\|\mu_x-\mu_y\|^2+\mathrm{tr}\big(\Sigma_x+\Sigma_y-2(\Sigma_x^{1/2}\Sigma_y\Sigma_x^{1/2})^{1/2}\big)$$

$\widehat{\mathrm{FD}}$ 是把樣本平均與樣本共變異數(ddof=1)代入上式所得的 plug-in 估計;fadtk 與 `eval_std/metrics.py` 都用這個定義。

## R1. 平均項的精確偏差 [DERIVED, exact]

$$E\|\bar x-\bar y\|^2=\|\Delta\mu\|^2+\mathrm{tr}\,\Sigma_x/n_x+\mathrm{tr}\,\Sigma_y/n_y$$

## R2. 一階偏差公式 [DERIVED,高斯、$n\gg d$、$P=Q$;SYNTHETIC 驗證]

在 $\Sigma$ 的特徵基底下,$\mathrm{BW}^2(\Sigma+E,\Sigma)$ 的 Hessian 為

$$g(\Delta)=\tfrac12\sum_{ij}\frac{\Delta_{ij}^2}{\lambda_i+\lambda_j}$$

Wishart 給出 $\mathrm{Var}(\hat\Sigma_{ij})=(\lambda_i\lambda_j+\delta_{ij}\lambda_i^2)/(n-1)$。合併兩邊得:

$$B_1(n_x,n_y)=\mathrm{tr}\Sigma\Big(\tfrac1{n_x}+\tfrac1{n_y}\Big)+\kappa(\Sigma)\Big(\tfrac1{n_x-1}+\tfrac1{n_y-1}\Big)$$

$$\kappa=\tfrac12\mathrm{tr}\Sigma+\tfrac12\sum_{i\ne j}\frac{\lambda_i\lambda_j}{\lambda_i+\lambda_j}$$

等向情形下 $\kappa=\sigma^2 d(d+1)/4$,所以偏差隨 $d^2/n$ 增長。

**SYNTHETIC 驗證**:$\lambda_i=1/i$,每格 400 次重複。

| d | n | MC 平均 FD ± SE | 公式 $B_1$ | 相對誤差 |
|---|---|---|---|---|
| 8 | 16 | 1.0106 ± 0.0133 | 1.0004 | +1.0% |
| 8 | 64 | 0.2410 ± 0.0034 | 0.2422 | −0.5% |
| 8 | 256 | 0.0599 ± 0.0009 | 0.0601 | −0.3% |
| 32 | 64 | 0.7946 ± 0.0041 | 0.8018 | −0.9% |
| 32 | 256 | 0.1976 ± 0.0010 | 0.1985 | −0.5% |
| 32 | 1024 | 0.0496 ± 0.0002 | 0.0495 | +0.2% |

10 個設定的誤差都在 ±1%,完整表見 json。

**文獻定位。**
- 「偏差依生成器而異、固定 n 比較會排錯」最早由 Chong & Forsyth(CVPR 2020,FID∞)提出。
- Chen–Li–Tian–Zhu(arXiv 2610.07114)證明 plug-in 偏差為 Θ(d²/n),並給出樣本最優的去偏估計(FID-RTD)。
- 我們的 $B_1$ 是同一個一階項的顯式形式,屬於整理,**不主張原創**。

**對本專案的意義**:MuQ-MuLan 的 clip 向量 $d=512$,每個 arm 只有 $n=40$,遠低於 $n\gg d$ 的條件,共變異數秩不足。因此:
- `FD_MuQMuLan_clip` 在報表中一律標為 unreliable;
- clip 層級改報無偏的 KID(R5)。

## R3. 多樣性偏差:崩縮的模型反而得到較好的 FD [DERIVED + SYNTHETIC]

$\kappa$ 對每個 $\lambda_i$ 單調遞增;x 端對角項的偏差是 $\sqrt{a_ib_i}/(2(n-1))$。

若模型 B 崩縮成 $\Sigma_B=c\,\Sigma_{\rm ref}$($c<1$,多樣性變低),則:
- 真實差距為 $\mathrm{FD}_B-\mathrm{FD}_A=\mathrm{tr}\Sigma(1-\sqrt c)^2>0$;
- 但 B 的有限樣本偏差比精確模型 A 小;
- 兩者相抵,小樣本時 B 可能被排在前面。

**SYNTHETIC**($d=32$,$\lambda_i=1/i$,每格 200 次重複;A、B 各自抽一份獨立的 reference,較成對比較保守):

| n | c | 真實差距 | E[FD_B]−E[FD_A] | P(FD 把 B 排前面) | P(KID 把 B 排前面) |
|---|---|---|---|---|---|
| 40 | 0.9 | 0.011 | −0.047 | **0.56** | 0.49 |
| 40 | 0.7 | 0.108 | −0.089 | **0.71** | 0.52 |
| 40 | 0.5 | 0.348 | −0.012 | 0.50 | 0.43 |
| 100 | 0.7 | 0.108 | +0.028 | 0.35 | 0.43 |
| 100 | 0.5 | 0.348 | +0.198 | 0.005 | 0.29 |
| 300 | 0.7 | 0.108 | +0.080 | 0.00 | 0.35 |
| 1000 | 0.7 | 0.108 | +0.099 | 0.00 | 0.16 |
| 1000 | 0.5 | 0.348 | +0.335 | 0.00 | 0.00 |

文獻:
- Chong & Forsyth 指出偏差依生成器而異、可能排錯;
- 「低多樣性者偏差較小,因此系統性占便宜」這個**方向**,在 2026-12-14 的搜尋中沒有找到明文;
- 但它可直接由 $\kappa$ 的單調性推出,**原創性低**,只作為本專案評估的注意事項。

結論:
1. $n=40$ 時,FD 的**期望值**就把崩縮模型排在前面(偏差主導);$c=0.7$ 時有 71% 的機率排錯。
2. KID 是無偏的,所以不會系統性排錯;但 $n\le 300$ 時近乎丟銅板,檢定力不足。
3. 本專案每個 arm、每個種子只有 40 首,clip 層級的 FD 與 KID 都不能拿來排序方法。只能報告:
   - 成對置換檢定的 p 值;
   - 與同模型不同種子之間的 noise floor 比較(§9)。

## R4. Frame pooling 的有效樣本數 [DERIVED]

用隨機效果模型 $x_{ij}=b_i+w_{ij}$:$i$ 是 clip($n_c$ 個),$j$ 是 frame($m$ 個),$\mathrm{Cov}(b)=\Sigma_B$,$\mathrm{Cov}(w)=\Sigma_W$。

frame 平均的共變異數是 $\Sigma_B/n_c+\Sigma_W/(n_cm)$,所以平均項偏差為

$$\mathrm{tr}\Sigma_B/n_c+\mathrm{tr}\Sigma_W/(n_c m)$$

$\hat\Sigma_{\rm frame}$ 中 $\Sigma_B$ 的部分只有 $n_c-1$ 個自由度。

推論:
- fadtk 的 FAD∞:
  - 做法是從所有 frame 有放回地抽 $n$ 個(25 個 $n$,從 500 到全部 frame 數),對 $1/n_{\rm frame}$ 做線性外插。
  - **更正(12-14 獨立審查 m1):** 從固定的 frame 池有放回重抽再對 $1/n$ 外插,截距等於整池的 plug-in FD(iid frame MC:plug-in 0.0435,截距 0.0422)。它沒有消掉原樣本的任何偏差,frame 層級的部分也沒有;原本「只消掉 $m\to\infty$ 的部分」的說法是錯的。
  - 因此截距仍含 $\mathrm{tr}\Sigma_B/n_c$、frame 層級偏差與 $\Sigma_B$ 估計所造成的 $\kappa$ 類偏差;它近似整池 plug-in FD,不是 $n_c\to\infty$ 時的 FD。
  - 「fadtk 用有放回抽樣」是讀 fadtk 原始碼(`np.random.choice(..., replace=True)`)得到的。
- 我們的修正版 `FDinf_clips`:
  - 以 clip 為單位子抽樣,對 $1/n_c$ 外插(`report.py:fd_inf_clips`)。
  - 與 fadtk 標準版並列報告,不取代它。
- 此結論尚未用真實 embedding 驗證;§9 會給 FD 對 $n_c$ 的實測曲線。

**文獻定位(2026-12-14 查核)。**
- Aristorenas,"Finite-Corpus Bias in Extrapolated Fréchet Audio Distance"(arXiv 2612.00226,2026-11-30):
  - 已指出 frame 級 FAD∞ 在錄音數固定時仍有偏差;
  - 提出錄音層級(cluster)bootstrap 偏差修正 $D_{BC}=2D-\overline{D_{\rm boot}}$;
  - 實驗只用合成高斯與 ESC-50 + VGGish,**沒有音樂、也沒有生成器輸出**;正文沒有解析偏差式。
- 因此 R4 的定性結論**不是原創**,引用該文。我們多出的只有:
  - 隨機效果模型下的一階式;
  - 在生成音樂上的實證:A0 兩個生成 seed 是「同分布」的天然虛無對;
  - 與 R3 方向性的結合。
- 本機已把錄音層級 bootstrap 修正(`FDbc_clips`,B=100)列為第三個並列版本。

## R5. Percentile bootstrap 不適用於 FD [DERIVED + SYNTHETIC]

有放回重抽會產生重複樣本,使 $\hat\Sigma$ 的有效樣本數下降,於是 bootstrap 分布整體再往上偏約 $B_1$。另外 FD ≥ 0,而真值 0 位在參數空間的邊界上。

**SYNTHETIC**:兩個相同分布($d=32$),95% percentile CI 涵蓋真值 0 的比例。

| n | 涵蓋率 | 一階偏差 $B_1$ |
|---|---|---|
| 40 | 0/100 | 1.293 |
| 100 | 0/100 | 0.511 |
| 300 | 0/100 | 0.169 |

規則:
- FD 不報 bootstrap CI。
- 比較兩個方法時,用**成對置換檢定**:同一 prompt 的兩個 arm 互換標籤;在 H0「兩個生成器同分布」下,這種互換是可交換的。
- clip 層級改用 KID:它是 U-statistic 且無偏,搭配置換 p 值。
- 逐段指標(AIME、Audiobox、MuQ 相似度)仍用 prompt bootstrap 的 percentile CI。這些是平均值,bootstrap 適用。

## R6. 訓練種子與 prompt 兩種變異 [DERIVED]

對 $S$ 個訓練種子、$P$ 個 prompt 的平均差 $\hat\Delta$:

$$\mathrm{Var}(\hat\Delta)=\sigma^2_{\rm seed}/S+\sigma^2_{b}/P+\sigma^2_{e}/(SP)$$

此處 $b_p$ 是 prompt × 方法的交互效果:同一批 prompt 在各 seed 重複使用(regen 的 40 個在 s42 與 s45 完全相同,dev300 也一樣),所以 $\sigma^2_b$ 只除以 $P$;$\sigma^2_e$ 包含生成噪音。(12-14 更正 m11:原式把 $\sigma^2_b$ 併進 $/(SP)$,低估了它。)
seed 層級的 sign-flip 是以這批 prompt 為條件的推論,不能直接推廣到新的 prompt。

prompt bootstrap 只涵蓋第二項;$S$ 很小時,它的 CI 會**過窄**。本機 2560 只有 s42、s45 兩個種子,$\sigma^2_{\rm seed}$ 只有 1 個自由度。所以:
- 逐種子分開報告;
- 不合併成單一 CI;
- 種子層級的結論只能來自 Codex 的多種子資料,用精確 sign-flip 檢定(`metrics.sign_flip_p`)。

## R7. KL-PaSST 的尾部與方向 [DERIVED]

官方定義(stable-audio-metrics `passt_kld.py`):
- PaSST 10 s 模型、32 kHz、mono、峰值正規化到 −1 dB;
- 10 s 視窗、5 s 重疊,視窗 logits 取平均後做 softmax(527 類);
- 計算 $\mathrm{KL}(p_{\rm gen}\|p_{\rm ref}+\epsilon)$,$\epsilon=10^{-6}$;
- 依 MusicCaps `ytid` **逐 prompt 配對**真實音訊。

audiocraft 的 `kld` 與它不同:
- 方向是 KL(ref‖gen);
- 用不重疊的 10 s 切塊、逐塊計算;
- **兩者的數值不可互比**。

單一配對的值上界約為 $\log(1/\epsilon)\approx 13.8$。當 reference 機率接近 0 而生成機率不小時,會主導平均,因此分布重尾。報告方式:
- 官方平均值;
- 中位數、10% 截尾平均;
- 由 $p_{\rm ref}<10^{-3}$ 的類別主導的配對比例。

本機無配對 reference(見 BLOCKERS B1/B11),**未計算**。

## R8. 視窗長度效應

MuQ-MuLan、CLAP、Audiobox 都以 10 s 左右的視窗訓練。30 s 音訊有三種處理方式:整段、切窗平均、只取某一窗。本機實測見 §9(`results/window_effects.json`)。

## R9. 與人類偏好的一致性

**無資料。** 本專案目前沒有已完成的人類偏好資料,因此任何自動指標(包括 AIME、Audiobox、CLAP、MuQ)都**未經人類驗證**,一律不得稱為「品質」。

## 9. 真實 embedding [REAL]

資料：本機重生的 2560 樣本模型與 base,每個 seed 40 個 development prompt。方法比較見 `BENCHMARK_2560_RESULTS.md`。

**Noise floor(同一個 base 模型、同樣 prompt、不同生成種子;真實 FD = 0):**
- FD-MERT(第 12 層、frame pooling)= 4.49。FD∞ 的 fadtk 式外插(frame 重抽樣、對 1/n_frames)= 4.36,clip 層級外插 `FDinf_clips` = 3.10,clip bootstrap 偏差修正 `FDbc_clips` = 1.05。
- 真實 FD 為 0,所以標準 frame 外插幾乎沒有去掉 40 首 clip 造成的偏差。這正是 R4(修正後)的預測:frame 重抽樣外插的截距約等於合併的 plug-in FD,即使 frame 獨立也去不掉 clip 數造成的偏差。clip 層級的修正比較接近 0,但仍是正的。這支持 §10 的規則：標準版照原定義報告，另外並列 clip 層級的修正版。
- FD 對 clip 數 n_c 的曲線(5 次重抽樣平均 ± SD):10 首 15.2 ± 1.9、20 首 8.6 ± 0.4、30 首 5.6 ± 0.3、40 首 4.5。隨 n_c 遞減，形狀近似 a + b/n_c(用 10 與 40 首兩點估計 a ≈ 0.9;這只是粗估，與 `FDinf_clips` 的外插方法不同)。方向與 R4 的偏差理論一致。
- KID(MuQ)= −3.9e−5,同 prompt 的 MuQ cosine 距離 = 0.410。
- 跨訓練 seed(不是精確的 null):A3 的 FD 4.16、A6 的 FD 3.29。A6 低於 floor,因為它的輸出多樣性較低。

**視窗效應(MuQ 全曲 vs 每 10 秒視窗;訓練 RM 每 10 秒):**
- A6 − A3 的 MuQ 文字對齊:s42 為 −0.047 / −0.033 / −0.057,s45 為 +0.002 / −0.022 / −0.043。s42 三個視窗與 s45 後兩個視窗為負，所以 A6 的文字對齊下降不只在尾段;最後 10 秒最大。
- A6 − A3 的訓練 RM:前兩個 10 秒是負的(−0.13 / −0.19、−0.17 / −0.18),最後 10 秒是正的(+0.21、+0.43)。
- 兩個 placebo 的 MuQ 視窗差都接近 0(|差| ≤ 0.011)。訓練 RM 的視窗差則不是:最後 10 秒 B1 − A3 = −0.14、A6_perm − A3 = −0.20。
- **多樣性分窗(`results/diversity_ci.json`,2026-12-14 15:35 加入):** A6 − A3 的跨 prompt 多樣性在三個視窗都顯著為負(0–10 秒 −0.151 / −0.141,10–20 秒 −0.203 / −0.170,20–30 秒 −0.149 / −0.115;置換 p 都是 0.0005);A0 與 placebo 都與 0 無法區分。所以多樣性下降不是只發生在結尾。
- 全曲與分窗平均的 MuQ 結論相同，所以這組資料上「整段 vs 切窗」不影響方法排序。

**反事實敏感度:** 見 `results/COUNTERFACTUAL_SENSITIVITY.csv`,摘要在 `BENCHMARK_2560_RESULTS.md` §3。

## 10. 報告規則摘要

| 指標 | 標準版(照原定義) | 一併報告的統計修正版 | 不可做 |
|---|---|---|---|
| FAD(fadtk + FMA-Pop) | fadtk FAD、fadtk FAD∞ | `FDinf_clips`、置換 p 值 | bootstrap CI;無 reference 時仍稱 FAD |
| FD/KID 漂移(本機,對 A0) | FD(plug-in) | KID 無偏、置換 p 值、noise floor | 稱為品質;n=40 時用來排序 |
| KL-PaSST | stable-audio-metrics 平均 | 中位數、截尾平均、尾部比例 | 與 audiocraft KLD 混用 |
| 逐段指標 | 平均值 | prompt bootstrap CI、逐種子結果 | 把兩個種子合併成單一 CI |
| 人類偏好 | — | — | 以任何自動指標代替 |
