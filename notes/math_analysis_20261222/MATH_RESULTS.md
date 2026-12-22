# Expr4 數學推導與數值驗證（M1–M7、P0-B、P0-C、P1-B、P1-C、P2）

日期：2026-12-22。分支 `codex/math-analysis`（從 `codex/expr4-phase3` c8eb969 分出）。程式在 `expr4/math_analysis/`（每項一支腳本，`run_all.py` 全跑約 2 分鐘，4 執行緒，固定 seed），數值結果在 `expr4/math_analysis/results/*.json`，測試 `expr4/math_analysis/tests/test_math_analysis.py`（11 項全部通過）。本文件只做分析，沒有用到 GPU 或叢集。

**標記規則**：每個敘述都會標成以下其中一種。
- 【定理】附證明或證明大綱，並用有限差分或 MC 檢查。
- 【假設】
- 【近似】註明適用範圍。
- 【模擬】註明 seed、n、CI。所有模擬都是玩具模型，**不是 ACE-Step 的證據**。
- 【實證】引用檔案與章節或行號。

**引用代號**：
- REPORT = `notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md`
- SUMMARY = `notes/final_inventory_20261222/FINAL_RESULTS_SUMMARY.md`
- MATH = `expr4/ext/docs/EXPR4_EXTENSION_MATH.md`
- P1A = `expr4/ext/docs/P1A_LEARNING_CURVE_AND_REWARD_HACKING.md`
- TS = `expr4/phase3/tables/training_stability.csv`
- LOGS = `expr4/results/training_logs.csv`
- P1AV = `expr4/ext/results/P1a/p1a_val_checkpoint_table.csv`
- INC = `expr4/ext/docs/PHASE2_INCREMENT_2026-12-20.md`

## 0. 總表

| 項目 | 主要結果 | 標記 | 強度 |
|---|---|---|---|
| M1 | DDPO 只有一個 inner epoch，所以 $\rho\equiv1$，clip 不會作用。DDPO 梯度是 $-A\nabla\log p/(TC)+\beta\nabla\mathrm{KL}$。NFT 梯度的閉式解對真實 `nft_loss` 的 autograd 誤差為 $4\times10^{-17}$，FD 誤差為 $10^{-9}$。線性高斯鏈中，DDPO 每項 reward 相關的 rms 只有 0.138（$\le1/\sqrt K$），NFT 為 0.714；在 G4、m4 下每座標 SNR 比 NFT/DDPO ≈ 4.0 | 定理＋近似 | 定理強；SNR 比為玩具校準 |
| M2 | 群組正規化後的 policy gradient 方向是 $\nabla E[R]/\mathrm{sd}(R)$（Stein）。特徵漂移斜率為 $\mathrm{corr}/\kappa^2$。漂移速度由相關係數決定，與偏差大小無關。共享偏差方向的累積比例為 $Tc^2/(Tc^2+s^2)$。實測 $\Delta$centroid/$\Delta$M3 = −875 Hz/M3 單位（s42 dose 射線，過原點 $R^2=0.99999$） | 定理＋模擬＋實證 | 強 |
| M3 | 平穩點 $\theta^*=(Q+2c\kappa)^{-1}g$，大 $c$ 時 $\Delta R\propto1/c$、$D\propto1/c^2$。Adam 下有兩個 regime，臨界 $c_{crit}=1/(k_1\eta T)$。實測 $\alpha=1.02$。FAD c-sweep 推得 $c_{crit}\approx0.06$–$0.11$ | 定理＋近似＋實證（單 seed） | 中 |
| M4 | batch-std 的 $\mathrm{SNR}^2=P(G-1)r^2$（Phase 3 的 4×4 是 1×4 的 2.17 倍）。$E[A^2]=\rho_w$，實測 0.64–0.68。MSE 與 KL 的換算為 $\kappa_{fwd}=0.795$。Adam 把隨機遊走等向化，所以 velocity 漂移比要達到實測的 4–10 倍，需要非等向增益 $\gamma\gtrsim100$ | 定理＋模擬＋近似 | 中 |
| M5 | $\min(z_1,z_2)=\text{mean}-\text{std}_2$，所以 R2 就是 E2 取 $k=1$。Clark 公式：校準點上 min 與 mean 的一階漂移相同。第二個 RM 對 hack 方向沒有反向偏差時，兩者都只能把 hack 減半 | 定理＋模擬 | 強 |
| M6 | tilt 的一階效應是 $\mathrm{Cov}_{p_0}(s,b)$，高斯情形漂移為 $\kappa v/\beta$，臨界 $\beta_{crit}=b_B/\log\frac{1-p_0}{p_0}$。FAD 對均值位移有一階項 $2\langle\delta,\mu_b-\mu_r\rangle$。v1 與 1.5 的 centroid 都降約 0.9–1.1 kHz | 定理＋實證 | 定理強；v1/1.5 解釋弱 |
| M7 | 只有改「方向」的方法能離開 trade-off 射線：Lagrangian 頻譜約束、PCGrad、FOA、帶反向偏差的第二 RM。改「大小」的方法只在射線上移動：$c$、LR、trust region、AR、grad-norm 平衡、EMA | 模擬（玩具） | 中 |
| P0-B | DDPO 動得少，主因是 KL：$\beta=.04$ 在 Adam 正規化單位下相當於 NFT $c\approx0.15$–$0.7$，使相干漂移只剩 0.30。次因是每次更新的訊號弱約 4 倍。不是 clip，也不是梯度範數本身（Adam 對尺度不變；每座標步長兩者都約 $0.26\eta$） | 近似＋實證 | 中 |
| P0-C | 列出 6 個假說。現有資料只能否定 H4（v1 頻譜移動並沒有比較少）。1.5 本身做過 NFT post-training，是混淆因子 | 假說 | 弱 |
| P1-B | $0.99^{50}=.605$、$0.99^{200}=.134$。ramp 比 .218/.372/.571。Adam 軌跡模型預測 u50 為 .22–.28，實測 .207–.238。預測 u100 為 .37–.41、u200 為 .57–.60。EMA 主要是延遲，加上初值殘留 | 定理＋模擬＋實證 | 中–強 |
| P1-C | GPU pilot 排序：① Lagrangian 頻譜約束（E1）② FOA（新）③ data-reg（E3）。AR、grad-norm、trust region 與 2-RM 的 E2 排在後面 | 模擬＋實證 | 中 |
| P2 | 玩具中頻譜 proxy 平均領先崩潰 59 次更新，divergence 領先 47，drift 領先 73（部分是套套邏輯），reward 成長率無效。真實 P1a：centroid、rolloff、HF 在 r100 觸發，CLAP 到 r200 才觸發（解析度 50 round） | 模擬＋實證（單 run） | 弱–中 |

---

## M1. DDPO 與 DiffusionNFT：更新方向、每項訊號、Adam 下的有效步長

### M1.1 目標函數與梯度

**【定理】DDPO 單 inner epoch。** 程式在 `expr4/algorithms/ddpo.py:41` 強制 `inner_epochs == 1`。`old[i, j]` 在同一組參數、同一輪、優化步之前計算（`:60`），所以 `diff = (joint − old)/(TC)`（`:87`）在精確算術下等於 0。
- 實際上只剩 bf16 的非決定性誤差，由 `first_pass_limit` 監控（`:90`）。
- 因此 $\rho=\exp(\mathrm{diff})=1$，clip 範圍 $1\pm10^{-4}$（`:39`，與官方 ddpo-pytorch 的 `train.clip_range` 相同）不會作用。
- 損失 $\max(-A\rho,-A\,\mathrm{clip}(\rho))$ 在 $\rho=1$ 時兩支相等，梯度是 $-A\nabla\rho=-A\nabla\log p_\theta/(TC)$。
- KL 項為 $\beta\,\|\mu_\theta-\mu_{ref}\|^2/(2\sigma_k^2)$（`:93`）。

$$\nabla_\theta L_{DDPO}=-\frac{A}{TC}\nabla_\theta\log p_\theta(x_{k+1}|x_k)+\beta\,w_k\nabla_\theta\,\mathrm{MSE}(v_\theta,v_{ref}),\quad w_k=\frac{b_k^2}{2\sigma_k^2}$$

驗證：autograd 誤差 $6.9\times10^{-18}$，FD 誤差 $1.6\times10^{-9}$（`m1` A2）。
- 【實證】P1a 的 `clip_binds` 欄位記錄的是 grad-norm clipping（>1.0），不是 ratio clip：DDPO 0/200，NFT 4/200（`expr4/ext/results/P1a/p1a_training_curves.csv`）。
- 結論：在 DDPO 動得少的分析中，**ratio clip 與 grad-norm clip 都不是原因**。

**【定理】$KL_k=w_k\,\mathrm{MSE}_k$。** 均值差為 $b_k\Delta v$，所以 $KL=b_k^2|\Delta v|^2/(2\sigma_k^2)$。閉式 $w_k=(1+a^2/2)^2(-dt)(1-t)/(2a^2t)$（$t<1$），相對誤差 $5.5\times10^{-16}$。數值重現報告（REPORT 第 4 部 §2）：
- $\beta w_0=1.633\times10^{-5}$
- $\beta w_{49}=6.200\times10^{-2}$
- $\beta\bar w=4.428\times10^{-3}$
- 與 NFT $c=10^{-4}$ 對應的 $\beta=9.03\times10^{-4}$

**【定理】NFT 梯度。** 對 `temporal_nft/tnft/objective.py:9` 的真實 `nft_loss`，分母 $w^\pm$ 是 detached（見 MATH §2），可得

$$\frac{\partial L}{\partial v_\theta}=\frac{1}{bFC}\Big[\frac{A_{max}}{\beta}\Big(r\frac{-2t\beta(x^+-x_0)}{w^+}+(1-r)\frac{2t\beta(x^--x_0)}{w^-}\Big)+2c(v_\theta-v_{ref})\Big]$$

在 $\theta=\theta_{old}$ 時化簡為 $-(2t^2/w)A(v^*-v_{old})+2c(v_\theta-v_{ref})$（$A=A_{max}(2r-1)$）。驗證：與 autograd 差 $4.2\times10^{-17}$，與 FD 差 $9.9\times10^{-10}$（`m1` A1）。

**【文獻，coordinator 轉述】** DiffusionNFT 論文本身沒有 reference 項。官方程式加了 `train.beta·mean‖v_θ−v_ref‖²`，預設 $10^{-4}$。所以我們的 $c_{ref}=10^{-4}$ 就是官方預設值，論文沒有報告對它的敏感度。

**【定理】優勢界。** 群組標準差下 $|A|\le\sqrt{G-1}$，batch 標準差下 $|A|\le\sqrt{P(G-1)}$。G=4 時 $r\in[0.327,0.673]$，4×4 時 $r\in[0.154,0.846]$，±5 的 clip 永遠不會作用。重尾 MC（$n=10^5$）的最大值都在界內。

### M1.2 每項 reward 相關：DDPO 的訊號天生稀釋

**【定理】線性高斯鏈。** 資料 $N(\theta,1)$ 下，精確速度為 $v=c(t)x-(t/\mathrm{den})\theta$，$\mathrm{den}=(1-t)^2+t^2$。Flow-SDE 遞推 $x_{k+1}=\alpha_kx_k+\beta_k\theta+\sigma_k\epsilon_k$。
- DDPO 第 $k$ 步的 score 是 $q_k\epsilon_k$，與終點 reward $R=x_K$ 的相關為 $\mathrm{corr}_k=\Phi_{k+1}\sigma_k/\mathrm{sd}(R)$。
- 由變異數分解，$\sum_k\mathrm{corr}_k^2=1-\Phi_{init}^2/\mathrm{Var}R\le1$，所以 rms corr $\le1/\sqrt K$。
- NFT 每項殘差 $v^*-v_{old}=((1-t)\epsilon-tz)/\mathrm{den}$，與 $R$ 的相關為 $t/\sqrt{\mathrm{den}}$，與步數無關。

數值（K=50、a=0.7）：
- DDPO：$\sum\mathrm{corr}^2=0.949$，rms 0.138，最大 0.290。
- NFT：rms 0.714，平均 0.633。
- MC（$n=4\times10^5$）最大誤差 0.003 / 0.002。

**【近似：高維、每座標單位敏感度】每座標 SNR。** 每個 prompt 有 G 支 clip、每支取 m 個 timestep。NFT 同一支 clip 的 m 項共享 $z$，所以 m 增加會飽和：

| G, m | DDPO | NFT | NFT/DDPO |
|---|---|---|---|
| 4, 1 | 0.18 | 1.13 | 6.3 |
| 4, 4（正式設定） | 0.36 | 1.43 | **4.0** |
| 4, 16 | 0.72 | 1.56 | 2.2 |

### M1.3 Adam：梯度大小與實際更新必須分開看

**【定理】尺度不變。** $g\to\lambda g$ 時，Adam 的更新在 $\epsilon\to0$ 下不變。數值上，梯度量級為 1 時，$\lambda\in[10^{-3},10^3]$ 的相對差 $\le1.5\times10^{-4}$。
- 在 DDPO 的實際每座標梯度（$1.4\times10^{-3}/\sqrt{5.5\times10^6}=6\times10^{-7}$）下，$\epsilon$ 佔 1.6%。梯度再縮小 10 倍，更新改變約 15%。
- 【實證】formal 梯度範數中位數：DDPO 0.00139，NFT 0.0138（r1–150），差 9.9 倍（LOGS）。**依定理，這 9.9 倍本身幾乎不影響 AdamW 的實際更新。**

**【實證＋模擬】實際更新量與梯度量分開量測（Phase 3，TS，9 runs × 50 updates）。**
- 每步 update norm 中位數 0.026–0.030，LoRA 參數數 5,505,024（P1A:92），LR $4\times10^{-5}$。換算每座標 rms 步長為 **$0.27\eta$**。
- 對應的梯度範數 0.0032–0.0044，比 NFT formal 小 3–4 倍，但步長不受影響。
- Adam 模擬的每座標步長，所有 arm 都是 $0.254$–$0.267\eta$，與梯度大小無關。

**【定理＋模擬】持續性與隱含 SNR。**
- 持續性 $P=\|\sum\Delta\theta\|/\sqrt{\sum\|\Delta\theta\|^2}$：純噪音 T=50 為 3.31，純訊號為 $\sqrt{50}=7.07$。
- 實測 $P=3.68$–$4.67$。由模擬反推的隱含每座標 $\rho=0.09$–$0.21$；因為有 c=1 的回復力，這是下界。
- 獨立一致性檢查：u50 每座標 rms 漂移 / $\eta$ 實測 7.6–11.0，模型 $\sqrt{50+(50\rho)^2}$ 給 7.1–12.2。
- 方向一致性 $|\hat m|/\sqrt{\hat v}\approx0.18$（模擬），代表兩種演算法都由噪音主導。

---

## P0-B. DDPO vs NFT 機制：為什麼 DDPO 動得少，為什麼 NFT 在 $c=10^{-4}$ 崩、$c\ge.3$ 不崩

### P0-B.1 Adam 正規化後的 OU 模型

**【近似：等向、噪音主導、線性化 KL】** 每座標 $g=-\mu+kx+\sigma\xi$。Adam 下 $\sqrt{\hat v}\approx\sigma$，得到 $x_{t+1}=(1-a)x_t+\eta(\rho+\xi')$，其中 $a=\eta k/\sigma$。
- 平衡點 $x^*=\mu/k$ 與優化器無關。
- 穩態標準差 $\eta/\sqrt{2a}$。

用 formal DDPO 的 KL 平台 .0019 與 $\tau_{KL}=31$ 校準（【實證】MATH §1），得到：
- $\tau_x=62$ round，$x_{rms}=3.3\times10^{-3}$。
- 預測 B3 reference/policy 梯度比為 0.090，實測 0.029–0.067（SUMMARY；位於同一量級）。
- 200 round 內相干漂移只剩自由情況的 0.30，隨機遊走變異數降為 1/6.5。

**關鍵推論【近似＋實證】：正則化的有效強度是它相對於 policy-gradient 噪音的梯度，不是係數本身。**
- DDPO $\beta=.04$ 的 B3 比為 .029–.067，是 NFT formal（$\le1.5\times10^{-4}$）的 193–447 倍。
- NFT c=1 自收斂後的比值為 .1–.2（INC:151–203）。
- 所以 DDPO $\beta=.04$ 在 Adam 單位下相當於 NFT $c\approx0.15$–$0.7$，而不是 $\beta\bar w$ 所暗示的 $4.4\times10^{-3}$。

### P0-B.2 分解：每座標 Adam 模擬（`m1` D）

**【模擬】** n=20000 座標 × 3 seeds，T=200。各參數的來源：
- $\rho_{NFT}$(1×4) = Phase 3 隱含 ρ 的中位數 0.151 ÷ pooled-ESS 因子 2.17 = 0.069。
- $\rho_{DDPO}=0.069/4.0=0.017$（M1.2 的比值）。
- 這是串接的近似。

| arm | 相干漂移（相對 DDPO formal） | 參數 MSD（相對 DDPO formal） |
|---|---|---|
| DDPO formal（β .04, LR 6e-4） | 1.00 | 1.00 |
| DDPO β=0 | **3.26** | 6.9 |
| DDPO XM β=9.03e-4 | 3.15 | 6.5 |
| DDPO 每 clip 16 timestep | 1.96 | 1.1 |
| DDPO LR 2e-3 | 1.05 | 3.2 |
| DDPO LR 1e-4 | 0.43 | 0.12 |
| NFT formal（c 1e-4, LR 1e-4） | 2.11 | 0.35 |
| NFT c=1 | 0.43 | 0.02 |

解讀（皆為【近似】）：
1. **沒有 KL 時，DDPO 的相干漂移是 NFT formal 的 1.5 倍。** LR 大 6 倍抵消了訊號弱 4 倍。所以「DDPO 動得少」的**主因是 KL 拉力**（×0.30），**次因是每次更新的訊號弱**。
   - 這與【實證】T13（β=0）崩潰一致：ΔM3 −1.587、ΔFAD +16.2（REPORT §14）。
   - 舊文件的預測 P1.2（β=0 仍溫和）被否證。本模型則預測 β=0 的漂移會達到崩潰等級。
2. 不是優化器步長造成的：每座標步長兩者都約 0.26η。
3. **參數空間的漂移 ≠ 函數空間的漂移。** DDPO 的參數 MSD 反而是 NFT 的 2.9 倍，因為 LR 大、隨機遊走多。Velocity 漂移要乘上非等向增益 $\gamma$（見 M4.3）。
4. LR 的效果：當 $aT\gg1$ 時，相干部分趨近 $\mu/k$ 而飽和，增加 LR 主要只增加隨機遊走。

**旋鈕效果總結【近似＋模擬】：**
- LR：見上表。
- KL 係數：β 降到 XM 值時相干漂移 ×3.2。
- $c_{ref}$：見 M3。
- 優勢正規化：仿射不變。batch-std 讓 policy 權重乘上 $\sqrt{\rho_w}$，R1/R2 相對 R0 的 reference 強度為 0.98/0.97，可忽略（M4）。
- rollout 數：DDPO 的 SNR $\propto\sqrt{Gm}$。NFT 對 m 飽和。
- timestep 取樣：DDPO 的 $\mathrm{corr}_k$ 集中在少數步，NFT 的 $t/\sqrt{\mathrm{den}}$ 隨 t 上升。均勻取 4/50 對 DDPO 不利。

### P0-B.3 NFT 崩潰模型

**【近似＋實證】**
- **自由漂移 regime（$a(c)T\ll1$）：** 漂移 $\approx\rho\eta T$，與 $c$ 無關。【實證】c-sweep 中 $c=10^{-4},10^{-3},10^{-2}$ 的 FAD 為 14.59、14.52、14.71，形成平台（REPORT §2.2 的 c-sweep 表），符合這個預測。
- **平衡 regime（$c\gg c_{crit}$）：** $s_{eq}\propto1/c$。實測 $c\in\{.3,.6,1,3\}$ 的 ΔM3 冪次 $\alpha=1.02$（M3）。
- **崩潰：** 自由漂移越過 M3 的峰值，因為 M3 對位移是非單調的。
  - c=.1：ΔM3 +0.197，但 FAD 11.8。
  - c=$10^{-4}$：ΔM3 −0.548。
  - 後期加速可由 LoRA 雙線性放大解釋（MATH §2，交叉點約 round 128）。
  - 【實證】P1a 的 centroid 為 1617 → 1370 → 900 → 581（r50–200），refdev 首次 ≥.05 出現在 r187。

---

## M2. 偏差 RM $r=r^*+b(x)$ 的漂移方向與速率

- **【定理】Stein：** $x\sim N(\theta,S)$ 時 $\nabla_\theta E[R]=S^{-1}\mathrm{Cov}(x,R)$，所以群組正規化 policy gradient 的期望方向是 $\nabla E[R]/\mathrm{sd}(R)$。MC $n=4\times10^5$ 對 FD 的最大誤差 0.005。
- **【定理】特徵斜率：** 線性 R、高斯 mean-shift 下，$\Delta f/\mathrm{sd}_f=(\mathrm{corr}(R,f)/\kappa^2)\,\Delta R/\mathrm{sd}_R$，其中 $\kappa^2$ 是 policy 可控的變異比例。每一步的方向中，「變暗」所佔的比例是 $\mathrm{corr}/\kappa$。MC 誤差 0.006。
- **【定理＋模擬】尺度不變：** 優勢對 $R\to aR+b$ 不變（誤差 $10^{-16}$），Adam 對 $g\to\lambda g$ 不變。所以 bias 的「大小」只透過 $\mathrm{corr}(R,e\cdot x)=\kappa_b/\sqrt{1+\kappa_b^2}$ 起作用：
  - $\kappa_b$ = 0.1 / 0.3 / 1 / 3 / 10 時，hack 方向佔漂移的比例為 0.11 / 0.30 / 0.50 / 0.67 / 0.87。
  - 真實方向的漂移相應被擠掉（16 seeds）。
- **【定理＋模擬】共享 vs prompt 特定：** 共享方向累積 $\propto T$，特定方向 $\propto\sqrt T$。共享方向的比例為 $Tc^2/(Tc^2+s^2)$，$c$=.2/.45/.6 時為 0.893/0.981/0.991，MC 誤差 $1.5\times10^{-4}$。**即使每步只有 20% 的變暗成分，200 步後位移有 89% 落在變暗方向。** 這是「低通」成為全 prompt 共同 hack 的機制。
- **【定理】帶 KL 的最優解：** 二次 $r^*$ 下 $\theta^*=(Q+\lambda I)^{-1}(Q(x^*-\mu_0)+\kappa e)$，hack 偏移為 $h=\kappa(Q+\lambda I)^{-1}e$。數值最佳化誤差 $9\times10^{-8}$。在「便宜方向」（$Q$ 很平）上 $h\approx\kappa e/\lambda$，所以 hack 與 $1/\lambda$ 成正比（呼應 M3）。
- **【實證】** within-prompt $\mathrm{corr}$(M3, centroid / HF / bandwidth) = −0.45 / −0.54 / −0.44（P1A:47）。$\Delta$centroid/$\Delta$M3 的中位數：
  - 1.5：−872 Hz
  - v1：−1085 Hz
  - P3E u100（R0 / R1 / R2）：−661 / −582 / −488
  - s42 dose 射線（c = .3, .6, 1, 3）過原點斜率 −875 Hz，$R^2=0.99999$，最大殘差 1.3 Hz：**hack 方向與劑量無關，只有長度隨劑量改變。**
  - 【近似】反推 1.5 Base within-prompt centroid 標準差的上界為 $875\times0.63/0.45\approx1.2$ kHz（open request R1）。

## M3. Reward 梯度與 reference 梯度的交互：平穩點與劑量反應

- **【定理（sympy）】** $J=g\theta-q\theta^2/2-c\kappa\theta^2$ 的解為 $\theta^*=g/(2c\kappa+q)$。$\lim_{c\to\infty}c\,\Delta R=g^2/(2\kappa)$，$\lim c^2D=g^2/(4\kappa)$。$Q$ 為 0 的方向，偏移 $g/(2c\kappa)$ 在 $c\to0$ 時發散（$c=10^{-4}$ 時為 2000）。
- **【近似＋模擬】Adam 兩個 regime：** $E x_T=(\rho/k)(1-(1-\eta k)^T)$，$k=ck_1$。模擬誤差 ≤2%（n=2×10⁴）。$c_{crit}=1/(k_1\eta T)$。
- **【實證擬合】** D100、s42、LR 1e-4：
  - ΔM3 為 .528 / .310 / .196 / .051（c = .3 / .6 / 1 / 3）。
  - 冪次 $\alpha=1.024$；單參數 $1/c$ 定律的最大殘差 0.033。
  - **外推失敗正好界定了 regime：** $1/c$ 定律預測 c=.1 時 ΔM3=1.66，實測 0.197；預測 c=$10^{-4}$ 時 1660，實測 −0.548。
  - ΔFAD 沿射線 $\approx2.65\,\Delta$M3（過原點），或 $0.057+2.50\,\Delta$M3。
  - c-sweep 的 FAD 以弱 c 平台（ΔFAD 7.90）正規化：c=.1 為 0.646，c=1 為 0.061。用抑制因子 $f(x)=(1-e^{-x})/x$ 反推，c=1 時 $\tau=12$–21 round，**$c_{crit}\approx0.06$–$0.11$**。
- **衝突（保留）：** c=1 的 600 round 長訓練中 ΔM3 從 .196 成長到 .294，ΔFAD 從 .46 成長到 .86。單一時間尺度 $\tau\le21$ 預測 u600 與 u200 相同。**假說：** 存在兩個時間尺度，即高曲率方向快速平衡，加上平坦「便宜方向」的慢漂移。
- **預測 PR3：** XM NFT（$c=4.428\times10^{-3}$）的 $aT$ 只有 0.04–0.07，抑制因子 0.96–0.98。

## M4. Gradient SNR、MSE 與 KL、漂移幾何

- **【定理＋模擬】**
  - 群組 std：$\mathrm{SNR}^2=PGc_G^2r^2$。
  - batch std：$\mathrm{SNR}^2=P(G-1)r^2$，在 $P\to\infty$ 時精確。raw batch std 會受 prompt 間變異輕微影響，MC 中 ≤5%。
  - MC（$n=2\times10^5$ batches，r=.3）在 P ≥ 4 時的最大相對誤差為 4.9%。
  - Phase 3 的 4×4 相對 Phase 2 的 1×4 SNR 提高 **2.17 倍**。
- **【實證】** $E[A^2]=\rho_w$：R0 / R1 / R2 為 0.644 / 0.668 / 0.678（TS 的 `adv_e_a2`）。所以 policy 項相對 reference 項的權重差異只有 2–3%，**R1/R2 的差異不是來自優勢尺度**。
- **【定理＋MC】MSE 與 KL：**
  - 高斯 mean-shift 下，fixed-bank MSE $=\kappa_{fwd}|\Delta\mu|^2$，$\kappa_{fwd}=0.795$（MC 相對誤差 $8\times10^{-15}$）。
  - 終點 KL $=|\Delta\mu|^2/2$；DDPO 路徑 KL 因子 $\sum w_k(t/\mathrm{den})^2=0.791$，是終點的 1.58 倍（資料處理不等式）。
  - 噪音地板：$E\hat D=D+2s_v^2$，變異數為 $(8Ds_v^2+8s_v^4)/n$（MC 相對誤差 2.5%）。$s_v=.0092$ 時地板 $2s_v^2=1.7\times10^{-4}$，AR 的目標 $\delta=6.06\times10^{-4}$ 只有地板的 3.6 倍。
- **【定理＋模擬】Adam 等向化：** Adam 讓每個座標每步都移動約 $0.23\eta$，不論它的梯度尺度大小。所以隨機遊走在輸出空間的增益是 $\mathrm{tr}(J^\top J)/P$，而相干漂移集中在敏感座標上。玩具中增益比 $\gamma=2.06$（P=3000，N=150）。
- **【近似】** 結合 P0-B.2 的分量，velocity 漂移比 NFT/DDPO 為：
  - $\gamma$ = 1 / 10 / 100 / ∞ 時：0.34 / 1.40 / 3.98 / 5.15。
  - 【實證】實測 4.1–10.0（fixed-bank r200 MSE：NFT .013–.032，DDPO .0029–.0034，SUMMARY）。
  - 若要與實測一致，需要 $\gamma\gtrsim100$。**預測 PR6：** DDPO 的 LoRA 參數漂移不小於 NFT（約 1.7 倍），但 velocity 漂移小 4–10 倍（open request R6）。

## M5. Mean vs Min ensemble

- **【定理】** $\min(z_1,z_2)=\frac{z_1+z_2}{2}-\frac{|z_1-z_2|}{2}=\text{mean}-\text{std}_2$，誤差 $4\times10^{-16}$。**R2 就是 E2 取 $k=1$。**
- **【定理（Clark 1961）＋MC $10^6$】** $\mathrm{Cov}(\min,f)=\mathrm{Cov}(z_1,f)\Phi(-a)+\mathrm{Cov}(z_2,f)\Phi(a)$，$a=(m_1-m_2)/s_d$，誤差 0.002。校準點（$m_1=m_2$）上，min 與 mean 的一階漂移方向**相同**；只有在 RM 開始系統性不一致之後才會分開，此時 min 跟著較低的那一個。
- **【定理＋MC】** 誤差相關為 $\rho$ 時，mean 的誤差變異為 $(1+\rho)/2$。min 多了偏差 $-\sqrt{(1-\rho)/\pi}$ 與額外變異 $(1-\rho)(1-2/\pi)/2$，誤差 0.0013。
- **【模擬】共享偏差的失效條件**（d=32，4×4，T=200，8 seeds）。M3 的 hack 偏差為 +0.6，第二個 RM 的偏差 $b_2$ 如下表：

| $b_2$ | 單 M3 hack 漂移 | mean | min |
|---|---|---|---|
| +0.6（同向） | 1.63 | 1.69 | 1.66 |
| 0（中立） | 1.63 | 1.23 | 1.02 |
| −0.6（反向，AB-like） | 1.63 | −0.06 | −0.03 |

  **ensemble 只有在第二個 RM 對 hack 方向有反向偏差時才有效。** 中立 RM 只把 hack 降到 60–75%，同向 RM 完全無效。
- **【實證】**
  - LPF 6 kHz 下 M3 +0.131、AB −0.517 / −0.698，表示對大幅低通，AB 是反向的。
  - 但 P3E u100 的 hack 斜率 R1/R2 相對 R0 只降到 0.88 / 0.74，hack 候選 B2 的 AB 甚至 +0.25 / +0.62。
  - per-clip LPF 偏差的 Spearman 只有 −0.06 到 −0.13。
  - 推論：**在 policy 實際移動的局部鄰域內，AB 的反向偏差很弱**，接近表中「中立」那一列。
  - 預測 PR2：R1/R2 仍沿同一方向變暗。

## M6. Generator 先驗 × RM 偏差

- **【定理】**
  - $\frac{d}{d\epsilon}E_{p_0e^{\epsilon b}}[s]=\mathrm{Cov}_{p_0}(s,b)$，數值積分誤差 $5\times10^{-12}$。
  - 高斯先驗 $N(m,v)$ 加線性偏差時，漂移恰為 $\kappa v/\beta$，誤差 $2\times10^{-16}$：**先驗在偏差方向的變異越大，漂移越多。**
- **【定理】** 偏差區域 $B$：$p^*(B)/p_0(B)=e^{b_B/\beta}/Z$。$p^*(B)>1/2$ 若且唯若 $\beta<b_B/\log\frac{1-p_0}{p_0}$（15 組數值全部一致）。
- **【定理】** 共變異固定時，FD 對生成均值位移 $\delta$ 的變化為 $\Delta FD=2\langle\delta,\mu_b-\mu_r\rangle+|\delta|^2$，sqrtm 誤差 $2\times10^{-15}$。Base 與 reference 均值不同時，FAD 的變化是**一階**的：
  - 往 reference 移動，FAD 先降，最多降 4.6。
  - 越過 reference 後再升。
  - 這解釋了 s42 中 ΔFAD 對 ΔM3 呈線性（2.5–2.65）。

## P0-C. v1 與 1.5 的耐受性：只能列為假說

| 假說 | 內容 | 現有資料能否分辨 |
|---|---|---|
| H1 shift | v1 的 shift 是 3（74% 的步落在 t>0.5），1.5 是 1。$w_k$ 與 $t/\sqrt{\mathrm{den}}$ 都依網格而變，所以有效步長不同 | 否。需要 shift 對齊的 v1 run（新 GPU，未排程） |
| H2 先驗質量 | v1 Base 較亮（+1139 Hz，但 v1 vocoder 上限約 16 kHz，不可比），偏差區域的先驗質量小，需要更多漂移（M6 定理） | 否。需要各 Base 池的 within-prompt centroid 分佈（R1、R2） |
| H3 FAD 幾何 | v1 Base 均值在 reference 的亮側，1.5 在附近，所以同樣變暗時 v1 的 FAD 降、1.5 的 FAD 升（M6 一階項） | 否。需要 VGGish 均值（R3） |
| H4 v1 動得少 | **被反駁**：v1 formal NFT 的 Δcentroid 為 −937 / −883 / −1108，1.5 s43/s44 為 −876 / −648（REPORT 第 4 部 §9） | **是（實證）** |
| H5 post-training 混淆 | 依文獻，ACE-Step 1.5 本身用 DiffusionNFT 加內在 reward 做過 post-training，但不清楚哪個公開權重包含這一步。1.5 可能已經「被推過一次」 | 否。查權重來源（文獻，不用 GPU） |
| H6 LoRA 大小 | v1 約 7.86M（估計）vs 1.5 的 5.51M。Adam 隨機遊走的範數 $\propto\sqrt{n}$ | 部分。需要漂移紀錄（R6） |

**不能**把「相對自身 Base 的改善」解讀成絕對品質較好，因為 v1 與 1.5 的頻譜指標不可直接比較。

## P1-B. EMA 動態（只做分析；預註冊的 EMA 主結果不變）

Phase 3 的 EMA：$\bar\theta\leftarrow.99\bar\theta+.01\theta$，常數、無 warm-up、初值 $\theta_0$（`expr4/ext/p3_math.py:15`，`p3_train.py:58`）。

- **【定理】**
  - 初值殘留 $\beta^n$：.605（u50）/ .366（u100）/ .134（u200），驗證了 .99^50 = .605 與 .99^200 = .134。
  - 記憶長度 $1/(1-\beta)=100$，穩態延遲 99 步。
  - ramp 位移比 $\rho_n=1-\beta(1-\beta^n)/(n(1-\beta))$ = .218 / .372 / .571。
  - $\sqrt n$ 軌跡為 .280 / .466 / .683。
  - 對 ramp 而言，EMA u200 ≈ raw u114。
- **【定理】warm-up 變體**（`train_variant.py:376`，$d_s=\min(\frac{1+s}{10+s},.99)$）：要到 $s\approx890$ 才達到 .99，所以前 200 步的權重 $\propto s^9$，延遲恰為已走步數的 10%，ramp 比 ≈ **0.90**，初值殘留 $<10^{-10}$。**與 Phase 3 的設定完全不同，兩者不可互換。**
- **【模擬 vs 實證】** Adam 軌跡（每座標，無回復力）的 $\|\bar\theta-\theta_0\|/\|\theta-\theta_0\|$：
  - u50：ρ = 0 / 0.1 / 0.2 / 0.5 時為 .275 / .259 / .240 / .222。
  - 實測 9 runs 為 **.207–.238**。實測偏低，與 raw 漂移 30→50 成長 38–75% 一致：軌跡介於 ramp 與加速之間。
  - **預測 PR1：** P3E S5 的 EMA/raw 漂移比，u100 ∈ [.36, .43]，u200 ∈ [.55, .62]。超出此範圍即否證。
- **過度保守還是只是延遲？**【近似】
  - u50 的 EMA 有 60.5% 的權重留在 $\theta_0$，這是 0.22 比值的主因（保守）。
  - 方向上沒有差異，比值符合同一軌跡的時間平均（延遲）。
  - 結論：**是延遲加初值殘留，不是方向不同。**
- **【實證＋近似】** P3E VAL20 s42 u100：raw ΔM3 為 +.121 / +.098 / +.086，EMA 為 −.010 / −.007 / −.014（REPORT §5）。線性反應預測 EMA 應為 .372 × raw = .045 / .036 / .032，實測約 0（CI 上界約 .002）。
  - 推論：M3 對位移的反應是**凸的或有門檻**；或者 raw 是超線性成長（u75 為 .040，u100 為 .121）。
  - 也有 −.01 的系統偏移。
  - 可檢驗的預測：EMA u200 的 ΔM3 ≈ raw 在 S5 檢查點（125/150/175/200）上的 EMA 加權平均，再經過同一個凸反應。所以 **EMA u200 的 ΔM3 會明顯小於 .57 × raw u200**。

## M7 / P1-C. 候選改善方法：推導、玩具比較、失效模式、排序

**玩具設定（【模擬】`m7`，d=8，4×4，T=200，Adam 2e-2，10 seeds）：**
- $q$ 是真品質，$h$ 是變暗方向。
- 訓練 RM 為 $q+0.8h$，第二個 RM 為 $q-0.6h$。
- 觀測 proxy $f=\rho_fh+$ 噪音。
- 獨立指標 $I=q-h^2/2$。

結果（$h/q$ 越小越好）：

| 方法 | 類型 | $\Delta q$ | $\Delta h$ | $\Delta I$ | $h/q$ |
|---|---|---|---|---|---|
| base（c=.01） | — | 3.62 | 3.43 | −2.28 | 0.95 |
| strong c=.3 | 大小 | 0.92 | 0.74 | 0.65 | 0.81 |
| trust region | 大小 | 1.31 | 1.25 | 0.53 | 0.95 |
| grad-norm 平衡 | 大小 | 3.47 | 3.10 | −1.35 | 0.89 |
| adaptive ref（AR） | 大小 | 0.20 | 0.14 | 0.19 | 0.68 |
| data-reg（E3） | 錨點 | 1.42 | 0.74 | 1.14 | 0.52 |
| FOA | 方向 | 3.74 | 2.25 | 1.20 | 0.60 |
| PCGrad（對 $-\nabla f$） | 方向 | 3.54 | 0.54 | 3.38 | 0.15 |
| Lagrangian $E f\le\epsilon$（E1） | 方向 | 3.54 | 0.35 | 3.45 | 0.10 |
| mean ensemble（反向 RM） | 方向 | 3.75 | 0.95 | 3.26 | 0.25 |
| min = E2 k=1（反向 RM） | 方向 | 3.72 | 0.34 | 3.65 | 0.09 |

**失效探針：**
- **proxy 弱（$\rho_f=.5$）：** FOA 降為 0.89，PCGrad 降為 0.71（Δh 2.47）。Lagrangian **過衝**，Δh = −0.77，反而往亮的方向推。
- **真品質部分偏亮（$q$ 含 $0.4h$）：** Lagrangian 的 Δq 從 4.93 降到 3.42，代價是真訊號。min 的 $h/q$ 從 0.09 升到 0.39。

**推導重點【定理/近似】：**
- **FOA**（feature-orthogonalized advantage，batch 內把 $R$ 對頻譜特徵做殘差化）：
  - 【定理】在 NFT tilt 下 $\Delta E[f]\propto\mathrm{Cov}(f,R_{res})=0$，所以觀測特徵的一階漂移為 0。
  - 只移除 proxy 能看到的部分。真實 within-prompt $\mathrm{corr}=-0.45$，代表 proxy 只解釋 20% 的 M3 變異，可能不足。用 3 個特徵（centroid、HF、bandwidth）做多變量殘差化可以改善。
  - 文獻類比是 ODIN 與長度控制的 AlpacaEval（指標性，未逐一核實）。
- **Lagrangian / primal-dual：** $\max E[R]$ s.t. $E[f]\ge f_0-\epsilon$。對偶更新 $\lambda\leftarrow[\lambda+\eta_\lambda(f_0-\epsilon-E f)]_+$。KKT 平穩點滿足 $\nabla E R=-\lambda\nabla Ef$。
  - 失效模式：proxy 噪音造成過衝、$\lambda$ 振盪（$\eta_\lambda$ 要小），以及真品質與亮度相關時付出真訊號。
- **大小型方法**（c、LR、trust region、AR、grad-norm、EMA）：
  - 【近似】在 Adam 下它們都只改變位移沿方向 $\nabla E R/\|\cdot\|$ 的長度，**方向不變**。
  - 【實證】s42 dose 射線的斜率與劑量無關（M2）。AR 也落在同一條曲線上（REPORT 第 4 部 §6）。
- **E2：** 只有 2 個 RM 時，$k=1$ 就是 R2，不必另跑。只有 $k>1$ 或 ≥3 個 RM 才有新資訊。

**GPU pilot 排序：**
1. **E1 Lagrangian 頻譜約束**：直接針對觀測到的 hack 方向，玩具中效果最好，失效模式也清楚。
2. **FOA**：便宜，不需新超參數，只動優勢。
3. **E3 data-reg**：玩具效果中等；有 FAD 汙染的疑慮（訓練音檔分佈與 FAD reference 接近時）。
4. 低優先：AR 變體、grad-norm 平衡、trust region、2-RM 的 E2。
5. E5（獨立指標選檢查點）不需要 GPU，用現有檢查點先做（見 P2）。

### Pilot 設計（三項都排在現有 wave 27/28 之後；用 dev 集 D100，不碰 test100）

**Pilot A：E1 Lagrangian 頻譜約束 NFT**
- **RQ：** 對「相對自身 Base 的 per-prompt centroid 比值」加約束，能否在 ΔM3 > 0 時保住 FAD？
- **H：** 在相同 ΔM3 下，ΔFAD 低於 dose 射線（$0.057+2.50\Delta$M3）。
- **Baseline：** 現有 dose 射線（s42，c = .3 / .6 / 1 / 3）。
- **Control：** 同程式路徑、$\lambda\equiv0$、c=.3、s42 的同時重跑，排除 runtime 漂移。
- **指標：** D100 上的 ΔM3、ΔFAD、Δcentroid、CLAP、AB。
- **成功：** 以下同時成立：
  - ΔM3 ≥ .2；
  - ΔFAD 比射線低 ≥ .3；
  - centroid ≥ .9 × Base；
  - CLAP 不低於 −.01。
- **停止：** $\lambda>100$、或 u200 時 ΔM3 < .1、或 centroid 反向超過 +10%（過衝）。停止時記為負面結果。
- **GPU-h：** 每 run 約 0.7 h 訓練＋0.5 h 評估。pilot＋control 約 2.4 h；通過 gate 後 s43/s44 複驗約 2.4 h。
- **Gate：** s42 達成功標準才開 s43/s44。

**Pilot B：FOA NFT**
- 與 Pilot A 共用 control。
- **H：** $\Delta$centroid/$\Delta$M3 從 −875 改善到 ≥ −600 Hz，且 ΔM3 ≥ .2。
- 成功、停止、gate 與 A 相同。另一條停止條件：ΔM3 < .1，表示 proxy 殘差化移除了全部訊號。
- **GPU-h：** pilot 1.2 h，複驗 2.4 h。

**Pilot C（條件式）：E3 data-reg**
- 只有在 A 與 B 都失敗時才做。
- 需要先在 CPU 上確認訓練音檔與 FAD reference 的重疊。
- **GPU-h：** pilot 1.2 h。

**總計：** 確定 3.6 GPU-h（A＋B＋共用 control），條件式最多加 6.0 GPU-h。

## P2. 早期預警

- **【模擬】設定**（`p2`）：玩具在 $h>h_0$ 後獨立指標快速下降。
  - 門檻只用 20 個校準用 control（強 c，不崩）決定。
  - 在 20 個崩潰＋20 個 control 的 held-out run 上評估，與校準 run 不重疊。
  - 崩潰時間中位數 122 次更新。

| 訊號 | 中位領先（更新數） | 偵測 | 誤報 |
|---|---|---|---|
| 頻譜 proxy $f$ | **59** | 20/20 | 0/20 |
| reward − 獨立指標 divergence | 47 | 20/20 | 0/20 |
| 參數 drift | 73 | 20/20 | 0/20 |
| ref/policy 梯度比 | 112 | 20/20 | 1/20 |
| reward 成長率 | — | 0/20 | 0/20 |

  **注意：** drift 與 ref/policy 比之所以能分開 control，部分原因是 control 本身 c 較大（套套邏輯），所以它們的領先是上界。有資訊量的是頻譜 proxy 與 divergence。reward 成長率太吵，完全無效。
- **【實證，描述性】** P1a V20 NFT s42（P1AV），檢查點每 50 round 一個：
  - centroid < 85% 起點、rolloff < 85%、HF < 70%：**都在 r100**。
  - CLAP < 起點 −.02：**r200**。
  - M3 首次下降：r200。
  - 頻譜訊號領先 CLAP 至少 50 round（解析度限制）。
  - 只有一個 run，沒有獨立的門檻驗證，**不能當成驗證過的預警規則**。
  - 訓練 reward 在 r151–175 為 +0.166、r176–200 為 −0.300，反轉太晚。
- **下一步（CPU）：** 用 Phase 2 / Phase 3 的多個 seed 做 leave-one-run-out 門檻校準。

---

## 可檢驗的預測與否證條件

| 編號 | 預測 | 否證條件 | 由誰檢驗 |
|---|---|---|---|
| PR1 | P3E S5 的 EMA/raw 漂移比：u100 ∈ [.36, .43]，u200 ∈ [.55, .62] | 超出範圍 | **wave 27 主線（P3E S5）** |
| PR2 | R1/R2 的 $\Delta$centroid/$\Delta$M3 在 −400 到 −750 Hz/單位，即與 R0 同方向，斜率差 ≤35% | R1 或 R2 在 ΔM3 > .1 時 centroid 不降 | **wave 27（R1/R2 test100 u200）**、F3/F4 |
| PR3 | XM NFT（c = 4.428e-3）崩得像 formal：FAD ≥ 13.6（5090 D100）、centroid ≤ .6 × Base。XM DDPO（β = 9.03e-4）的相干漂移約為 formal DDPO 的 3 倍，可能出現類似 T13 的退化 | XM NFT 的 ΔFAD < +4 且 centroid ≥ .8 × Base | XM run（YAML 已存在，若有排程） |
| PR4 | v1 DDPO（V1C/D/E）：\|ΔM3\| ≤ .2；velocity 漂移 ≪ v1 NFT；若 ΔM3 可測，斜率在 −900 到 −1400 Hz | v1 DDPO 的 ΔM3 > .4 或 FAD 退化可與 NFT 相比 | **wave 27b（v1 DDPO）** |
| PR5 | wave 28 SFT：formal NFT 斜率在 −600 到 −1100 Hz；SFT DDPO 的 \|ΔM3\| ≤ .15；SFT R1 的斜率 ≥ .65 × SFT R0 | SFT NFT 的 ΔM3 > .3 但 centroid 不降 | **wave 28** |
| PR6 | DDPO 的 LoRA 參數漂移 ≥ NFT formal（約 1.7 倍），但 velocity 漂移小 4–10 倍 | DDPO 參數漂移 < .5 × NFT | open request R6（不用 GPU） |
| PR7 | v1 R0/R1（F3/F4，P3E recipe）的 EMA/raw u50 ∈ [.20, .28]，與 backbone 無關 | 超出範圍 | **F3/F4** |
| PR8 | EMA u200 的 ΔM3 < .57 × raw u200 的 ΔM3（凸反應） | EMA ≥ .57 × raw | **wave 27 主線（P3E S5）** |

## Open requests（需要叢集數字，本軌道不碰叢集）

- **R1：** X06 Base 池的 within-prompt centroid 標準差，以及 corr(M3, centroid)。用來檢驗 M2 的上界 1.2 kHz。
- **R2：** v1、1.5、SFT 各 Base 池的 centroid 分佈（H2）。
- **R3：** VGGish 嵌入均值：各 Base、各 FAD reference（H3、M6 一階項）。
- **R4：** D100 reference 的 centroid。
- **R5：** c=1 與 v1 run 的 fixed-bank 漂移。
- **R6：** formal DDPO/NFT 的 LoRA $\|\theta-\theta_0\|$ 與每步 update norm（PR6）。
- **R7：** r200 時 LoRA B 的 RMS（雙線性放大）。
- **R8：** P3E u101–200 的訓練 log（PR1、PR8）。
- **R9：** 1.5 公開權重是否包含 NFT post-training（H5，文獻）。

## E1–E5 支持與反對

- **E1 Lagrangian 頻譜約束——支持（排第一）。** 它會改方向，玩具中 $h/q$ 從 0.95 降到 0.10。失效模式是 proxy 噪音造成過衝，以及真品質偏亮時要付出代價。對策：用相對自身 Base 的約束加容忍度，對偶步長要小。
- **E2 mean − k·std——反對另跑。** 2 個 RM 時 $k=1$ 就是 R2（定理）。只有 $k>1$ 或 ≥3 個 RM 才有意義。而且第二個 RM 沒有反向偏差時，ensemble 本身就有上限（M5）。
- **E3 data-reg——中性偏弱。** 錨定在資料而不是 Base，玩具中 $h/q$ 為 0.52，但 Δq 也較小。FAD 汙染的風險必須先在 CPU 上排除。
- **E4 用 LPF 負樣本重訓 M3 head——原則上支持。** 它直接讓 $b\to0$，Stein 方向中變暗的比例也跟著消失。但 per-clip LPF 偏差很弱（Spearman 約 −.1），與 policy 實際的 hack 方向（within-group corr −.45 到 −.54）不一定相同。另一風險是 hack 換到新的共享方向（M2 共享方向機制），形成打地鼠。
- **E5 獨立指標選檢查點或早停——支持，不需 GPU。** P2 顯示頻譜訊號領先。但它只在射線上選點，不改方向。另外 winner's curse 偏差約 $\sigma e_K$（$e_6\approx1.27$），需要獨立的選擇集。

## 重現

```
cd expr4 && OMP_NUM_THREADS=4 python -m math_analysis.run_all      # 約 2 分鐘
OMP_NUM_THREADS=4 python -m pytest math_analysis/tests -q           # 11 passed
```

所有 seed 都固定。results/*.json 保留 6 位有效數字。
