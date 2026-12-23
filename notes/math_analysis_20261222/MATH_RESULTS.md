# Expr4 數學推導與數值驗證（M1–M7、P0-B、P0-C、P1-B、P1-C、P2；Phase 2；Phase 3：epsilon 機制）

日期：2026-12-22。分支 `codex/math-analysis`（從 `codex/expr4-phase3` c8eb969 分出）。程式在 `expr4/math_analysis/`（每項一支腳本，`run_all.py` 全跑約 2 分鐘，4 執行緒，固定 seed），數值結果在 `expr4/math_analysis/results/*.json`，測試在 `expr4/math_analysis/tests/`（`test_math_analysis.py`、`test_xm_score.py`、`test_p3.py`，共 35 項全部通過；Phase 1 時為 11 項）。Phase 1 只做分析，沒有用到 GPU 或叢集；Phase 2 在實驗室 CPU（2 核、≤ 3 GiB、nice 19）唯讀讀取 checkpoint 與 B3 JSON，沒有用到 GPU；Phase 3 同樣只在實驗室 CPU 唯讀讀取既有 checkpoint 的 optimizer state，沒有新訓練、沒有用到 GPU。**Phase 3 撤回了 Phase 2「eps 解釋 DDPO 那 24% 收縮、留給 KL 的空間 ≤ 4%」的讀法（P3-2a）；下面的 Phase 2 段落保留原文，並在相關處加上指向 P3-2a 的註記。**

**標記規則**：每個敘述都會標成以下其中一種。
- 【定理】附證明或證明大綱，並用有限差分或 MC 檢查。
- 【假設】
- 【近似】註明適用範圍。
- 【模擬】註明 seed、n、CI。所有模擬都是玩具模型，**不是 ACE-Step 的證據**。
- 【實證】引用檔案與行號（file:line）。
- 【假說】尚未檢驗的機制解釋，並註明裁決實驗。
- 【文獻】引用 LIT 的行號；不在 LIT 中的標【文獻，未核實】。

**引用代號**：
- REPORT = `notes/final_inventory_20261222/COMPLETE_RESEARCH_REPORT.md`
- SUMMARY = `notes/final_inventory_20261222/FINAL_RESULTS_SUMMARY.md`
- MATH = `expr4/ext/docs/EXPR4_EXTENSION_MATH.md`
- P1A = `expr4/ext/docs/P1A_LEARNING_CURVE_AND_REWARD_HACKING.md`
- TS = `expr4/phase3/tables/training_stability.csv`
- LOGS = `expr4/results/training_logs.csv`
- P1AV = `expr4/ext/results/P1a/p1a_val_checkpoint_table.csv`
- INC = `expr4/ext/docs/PHASE2_INCREMENT_2026-12-20.md`
- LIT = `notes/literature_20261222/LITERATURE_REVIEW.md`（commit ba88b72，分支 `codex/expr4-phase3`）

## 0. 總表

| 項目 | 主要結果 | 標記 | 強度 |
|---|---|---|---|
| M1 | DDPO 只有一個 inner epoch，所以 $\rho\equiv1$；`first_pass_limit` = clip/2，clip 在構造上不可能 bind。DDPO 梯度是 $-A\nabla\log p/(TC)+\beta\nabla\mathrm{KL}$。NFT 梯度的閉式解對真實 `nft_loss` 的 autograd 誤差為 $4\times10^{-17}$，FD 誤差為 $10^{-9}$。線性高斯鏈中，DDPO 每項 reward 相關的 rms 只有 0.138（$\le1/\sqrt K$），NFT 為 0.714；在 G4、m4 下每座標 SNR 比 NFT/DDPO ≈ 4.0 | 定理＋近似 | 定理強；SNR 比為玩具校準 |
| M2 | 群組正規化後的 policy gradient 期望方向是 $\nabla E[R]/\mathrm{sd}(R)$（Stein；以母體 sd，組內估計 sd 時僅在高斯線性下成比例）。特徵漂移斜率為 $\mathrm{corr}/\kappa^2$。漂移速度由相關係數決定，與偏差大小無關。共享偏差方向的累積比例為 $Tc^2/(Tc^2+s^2)$。實測 $\Delta$centroid/$\Delta$M3：s42 四個劑量點 −871 至 −882 Hz（單 seed，3 點共享 c=1 的量測，描述性）；其他 1.5 run 為 −592 至 −1027 Hz | 定理＋模擬＋實證 | 中（定理強；實測比值為描述性） |
| M3 | 平穩點 $\theta^*=(Q+2c\kappa)^{-1}g$，大 $c$ 時 $\Delta R\propto1/c$、$D\propto1/c^2$。Adam 下有兩個 regime，臨界 $c_{crit}=1/(k_1\eta T)$。實測 $\alpha=1.02$（單 seed 4 點；只算 c=3 點的 CI 就給 0.86–1.27）。$c_{crit}$ 量級約 0.1（單 seed、含舊 runtime；run-to-run FAD SD 2.31 使 c=.1 點只約束到 0.04–0.8） | 定理＋近似＋實證（單 seed） | 中 |
| M4 | batch-std 的 $\mathrm{SNR}^2=P(G-1)r^2$；群組 std 公式是小 $r$ 近似（MC 差 2–3%）。Phase 3 的 4×4 約為 1×4 的 2.0–2.2 倍。$E[A^2]=\rho_w$，實測 0.64–0.68。MSE 與 KL 的換算為 $\kappa_{fwd}=0.795$。velocity 漂移比模型（輸入含 LR、KL/reference 拉力、每步訊號 ρ、Adam、T）即使 $\gamma\to\infty$ 也只到 4.46 倍。Phase 2 的配對 bootstrap 顯示：單 seed 的 s42/s43 差距確實超出 4.46；run 層級（3 NFT seed / 5 DDPO seed，依 NUMERICAL_AUDIT 排除 R04）的 log 尺度 Welch t 區間為 6.9 [2.5, 19.1]。**run 層級比值無法裁決上限；但上限所依據的 M1-D 等向拉力 $k=26.9$ 已被 Phase 2 參數層級資料否證（Q1 L1）** | 定理＋模擬＋近似 | 中 |
| M5 | $\min(z_1,z_2)=\text{mean}-\text{std}_2$（$\text{std}_2$ 為兩值的母體標準差，ddof=0），所以 R2 就是 E2 取 $k=1$（若 ddof=1 則對應 $k=1/\sqrt2$）。Clark 公式：校準點上 min 與 mean 的一階漂移相同。第二個 RM 對 hack 方向沒有反向偏差時，只能把 hack 降到 63–76% | 定理＋模擬 | 強 |
| M6 | tilt 的一階效應是 $\mathrm{Cov}_{p_0}(s,b)$，高斯情形漂移為 $\kappa v/\beta$，臨界 $\beta_{crit}=b_B/\log\frac{1-p_0}{p_0}$。FAD 對均值位移有一階項 $2\langle\delta,\mu_b-\mu_r\rangle$。v1 formal NFT 的 centroid 降 0.88–1.11 kHz，1.5 s43/s44 降 0.65–0.88 kHz（跨 backbone 頻譜不可比） | 定理＋實證 | 定理強；v1/1.5 解釋弱 |
| M7 | 只有改「方向」的方法能離開 trade-off 射線：Lagrangian 頻譜約束、PCGrad、FOA、帶反向偏差的第二 RM。改「大小」的方法只在射線上移動：$c$、LR、trust region、AR、grad-norm 平衡、EMA | 模擬（玩具） | 中 |
| P0-B | DDPO 動得少的機制（假說，由玩具 Adam 模擬推得）：KL 拉力（×0.30）可能比每步訊號弱（÷4）更重要。**Phase 2 實測修正：** M1-D 的 DDPO 拉力 $k=26.9$ 讓隨機漫步只剩自由漫步的 15%，真實 checkpoint 是 74–76%（5 seed），所以 M1-D 的等向 KL 拉力強度（$k=26.9$）與資料不符（較弱的等向拉力未被排除）。**Phase 3 修正（P3-2a）：** L3b 與 .75 的幾 % 吻合是兩個效應抵消：經校準、含 eps 與實測梯度尺度非平穩的純雜訊重播（U3），其 $d^2$ 比實測長約 35%（實測／重播 .734–.748，5 seed）。eps 是真實但溫和的收縮（去掉 eps，更新長 13–17%）。β 有小而一致的效應（β 減半時，相對重播的比值 ρ_U3 增 2–7%，5/5 同 seed 配對，集中在 v／o；原始 $d^2$ 增 4–12%，其中一部分來自兩臂的非平穩差異）。其餘約 25% 的收縮來源未識別（逐座標間歇未排除，見 P3-2 校準 C5）。Phase 2「留給 KL 的空間 ≤ 4%」撤回。Phase 2 寫的「與 REPORT 第 4 部 §6（:1715, :1722）及 SUMMARY 結論 5（SUMMARY:12）的『SNR 為主』讀法衝突」也一併撤回：Phase 3 顯示 DDPO 的位移是 optimizer 雜訊漫步，沒有可偵測的相干分量（P3-2c、P3-5），與「每步 reward 訊號弱」相容；XM DDPO（PR3）檢驗 β 的部分。ratio clip 在構造上不會 bind；梯度範數本身因 Adam 尺度不變而影響小；每座標步長 NFT 實測 $0.27$–$0.31\eta$，DDPO r200 checkpoint 的 Adam 狀態步長 .215–.289η（Phase 2 Q1-A；定義與 NFT 的 log 平均步長不同） | 假說＋近似＋實證 | 弱–中 |
| P0-C | 列出 6 個假說。現有資料不支持 H4（弱證據：v1 頻譜移動並沒有比較少，但跨 backbone 頻譜不可比）。依文獻，1.5 本身做過 NFT post-training，是混淆因子 | 假說 | 弱 |
| P1-B | $0.99^{50}=.605$、$0.99^{200}=.134$。ramp 比 .218/.372/.571。Adam 軌跡模型預測 u50 為 .22–.28，實測 .207–.238（9 runs 中 4 個低於下緣）。預測 u100 為 .39–.42、u200 為 .58–.60（PR1 容忍帶 [.36, .43] / [.55, .62]）。EMA 主要是延遲，加上初值殘留 | 定理＋模擬＋實證 | 中 |
| P1-C | GPU pilot 排序：① Lagrangian 頻譜約束（E1）② FOA（新）③ data-reg（E3）。AR、grad-norm、trust region 與 2-RM 的 E2 排在後面 | 模擬＋實證 | 中 |
| P2 | 玩具中頻譜 proxy 平均領先崩潰 59 次更新，divergence 領先 47，drift 領先 73（部分是套套邏輯），reward 成長率無效。真實 P1a：centroid、rolloff、HF 在 r100 觸發，CLAP 到 r200 才觸發（解析度 50 round） | 模擬＋實證（單 run） | 弱–中 |

---

## M1. DDPO 與 DiffusionNFT：更新方向、每項訊號、Adam 下的有效步長

### M1.1 目標函數與梯度

**【定理】DDPO 單 inner epoch。** 程式在 `expr4/algorithms/ddpo.py:41` 強制 `inner_epochs == 1`。`old[i, j]` 在同一組參數、同一輪、優化步之前計算（`:60`），所以 `diff = (joint − old)/(TC)`（`:87`）在精確算術下等於 0。
- 實際上只剩 bf16 的非決定性誤差，由 `first_pass_limit` 監控（`:90`）。`expr4/configs/expr4.yaml:52` 把它設為 $5\times10^{-5}$ = clip_range/2：$|\mathrm{diff}|$ 一超過就中止，所以 clip **在構造上不可能 bind**。
- 因此 $\rho=\exp(\mathrm{diff})=1$，clip 範圍 $1\pm10^{-4}$（`:39`；`expr4.yaml:49`）不會作用。【文獻】官方 ddpo-pytorch 的 `train.clip_range` 也是 $10^{-4}$（LIT:12, :55）。
- 損失 $\max(-A\rho,-A\,\mathrm{clip}(\rho))$ 在 $\rho=1$ 時兩支相等。`torch.maximum` 在引數相等時把梯度各分 ½，而兩支的梯度相同，所以總梯度是 $-A\nabla\rho=-A\nabla\log p_\theta/(TC)$。
- KL 項為 $\beta\,\|\mu_\theta-\mu_{ref}\|^2/(2\sigma_k^2)$（`:93`）。

$$\nabla_\theta L_{DDPO}=-\frac{A}{TC}\nabla_\theta\log p_\theta(x_{k+1}|x_k)+\beta\,w_k\nabla_\theta\,\mathrm{MSE}(v_\theta,v_{ref}),\quad w_k=\frac{b_k^2}{2\sigma_k^2}$$

驗證：autograd 誤差 $6.9\times10^{-18}$，FD 誤差 $1.6\times10^{-9}$（`m1` A2）。
- 【實證】LOGS 中 200 個 DDPO round 的 `ddpo_clip_fraction` 全為 0，`ddpo_first_pass_max` 全為 0.0。
- 【實證】P1a 的 `clip_binds` 欄位記錄的是 grad-norm clipping（>1.0），不是 ratio clip：DDPO 0/200，NFT 4/200（`expr4/ext/results/P1a/p1a_training_curves.csv`）。
- 結論：在 DDPO 動得少的分析中，**ratio clip 與 grad-norm clip 都不是原因**。

**【定理】$KL_k=w_k\,\mathrm{MSE}_k$。** 均值差為 $b_k\Delta v$，所以 $KL=b_k^2|\Delta v|^2/(2\sigma_k^2)$。閉式 $w_k=(1+a^2/2)^2(-dt)(1-t)/(2a^2t)$（$t<1$），相對誤差 $5.5\times10^{-16}$。數值重現報告（REPORT:1453–1456）：
- $\beta w_0=1.633\times10^{-5}$
- $\beta w_{49}=6.200\times10^{-2}$
- $\beta\bar w=4.428\times10^{-3}$
- 與 NFT $c=10^{-4}$ 對應的 $\beta=9.03\times10^{-4}$

**【定理】NFT 梯度。** 對 `temporal_nft/tnft/objective.py:9` 的真實 `nft_loss`，分母 $w^\pm$ 是 detached（見 MATH §2），可得

$$\frac{\partial L}{\partial v_\theta}=\frac{1}{bFC}\Big[\frac{A_{max}}{\beta}\Big(r\frac{-2t\beta(x^+-x_0)}{w^+}+(1-r)\frac{2t\beta(x^--x_0)}{w^-}\Big)+2c(v_\theta-v_{ref})\Big]$$

在 $\theta=\theta_{old}$ 時化簡為 $-(2t^2/w)A(v^*-v_{old})+2c(v_\theta-v_{ref})$（$A=A_{max}(2r-1)$）。驗證：與 autograd 差 $4.2\times10^{-17}$，與 FD 差 $9.9\times10^{-10}$（`m1` A1）。

**【文獻】**（LIT:11, :58, :392）DiffusionNFT 論文本身沒有 reference 項（方法段無 KL 或參考模型項）。官方實作 `NVlabs/DiffusionNFT` 加了 `train.beta·mean‖v_θ−v_ref‖²`，預設 $10^{-4}$。所以我們的 $c_{ref}=10^{-4}$ 就是官方預設值，論文沒有報告對它的敏感度。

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
- 每步 update norm 中位數 0.026–0.030，LoRA 參數數 5,505,024（P1A:92），LR $4\times10^{-5}$。換算每座標 rms 步長為 **$0.27$–$0.31\eta$**（9 runs，NFT Phase 3）。
- 對應的梯度範數 0.0032–0.0044，比 NFT formal 小 3–4 倍，但步長不受影響。
- Adam 模擬的每座標步長，所有 arm 都是 $0.254$–$0.267\eta$，與梯度大小無關。

**【定理＋模擬】持續性與隱含 SNR。**
- 持續性 $P=\|\sum\Delta\theta\|/\sqrt{\sum\|\Delta\theta\|^2}$：純噪音 T=50 為 3.31，純訊號為 $\sqrt{50}=7.07$。
- 實測 $P=3.68$–$4.67$。由模擬反推的隱含每座標 $\rho=0.09$–$0.21$；因為有 c=1 的回復力，這是下界。
- 獨立一致性檢查：u50 每座標 rms 漂移 / $\eta$ 實測 7.6–11.0，模型 $\sqrt{50+(50\rho)^2}$ 給 7.1–12.2。
- 方向一致性 $|\hat m|/\sqrt{\hat v}\approx0.18$（模擬），代表兩種演算法都由噪音主導。
- 【假設】以上的等向圖像忽略了 LoRA B=0 初始化造成的早期非等向：第 1 步時 A 的梯度恰為 0；實測第 1 步 update norm 為 0.0571，相當於 $0.61\eta$ rms（TS 第 1 列），不是 $\eta$。

---

## P0-B. DDPO vs NFT 機制：為什麼 DDPO 動得少，為什麼 NFT 在 $c=10^{-4}$ 崩、$c\ge.3$ 不崩

### P0-B.1 Adam 正規化後的 OU 模型

**【近似：等向、噪音主導、線性化 KL】** 每座標 $g=-\mu+kx+\sigma\xi$。Adam 下 $\sqrt{\hat v}\approx\sigma$，得到 $x_{t+1}=(1-a)x_t+\eta(\rho+\xi')$，其中 $a=\eta k/\sigma$。
- 平衡點 $x^*=\mu/k$ 與優化器無關。
- 穩態標準差 $\eta/\sqrt{2a}$。

用 formal DDPO 的 KL 平台 .0019 與 $\tau_{KL}=31$ 校準（【實證】MATH:52, :94–97），得到：
- $\tau_x=62$ round，$x_{rms}=3.3\times10^{-3}$。
- 預測 B3 reference/policy 梯度比為 0.090，實測 0.029–0.067（REPORT:1467 的 B3T，只有 s43/s44；s42 未通過線性檢查，PENDING，REPORT:1469），位於同一量級。
- 200 round 內相干漂移只剩自由情況的 0.30，隨機遊走變異數降為 1/6.5。

**關鍵推論【近似（數量級）＋實證】：正則化的有效強度是它相對於 policy-gradient 噪音的梯度，不是係數本身。**
- DDPO $\beta=.04$ 的 B3 比為 .029–.067，是 NFT formal（$\le1.5\times10^{-4}$）的 193–447 倍。
- NFT c=1 自收斂後的比值為 .1–.2（INC:189）。
- 所以 DDPO $\beta=.04$ 在 Adam 單位下約相當於 NFT $c\approx0.15$–$0.7$（數量級），而不是 $\beta\bar w$ 所暗示的 $4.4\times10^{-3}$。
- 【假設】這個換算假設比值隨 $c$ 線性，且兩者在相近的 refdev $D$ 下比較。來源公式是 ratio ≈ $6.4c\sqrt D$（REPORT:1494）；若 $D$ 不同，需乘 $\sqrt{D_{NFT}/D_{DDPO}}$（兩者漂移未匹配，R5）。DDPO 的比值只有 s43/s44。

### P0-B.2 分解：每座標 Adam 模擬（`m1` D）

**【模擬】** n=20000 座標 × 3 seeds，T=200。各參數的來源：
- $\rho_{NFT}$(1×4) = Phase 3 隱含 ρ 的中位數 0.151 ÷ pooled-ESS 因子 2.17 = 0.069（2.17 是理論值；MC 給 2.04–2.12，影響 4–6%）。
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

解讀（皆為玩具【模擬】，輸入是串接的近似）：
1. **【假說（模擬）】** 沒有 KL 時，玩具中 DDPO 的相干漂移是 NFT formal 的 1.5 倍（LR 大 6 倍抵消了訊號弱 4 倍）。據此推得：KL 拉力（×0.30）**可能**比每步訊號弱（÷4）更重要。
   - **這與既有讀法衝突。** REPORT:1715 認為長訓練符合「低 SNR 隨機遊走」，不符合「被 KL 綁住」。REPORT:1722 指出 DDPO 的平均係數落在不會讓 NFT 減速的 c=1e-3 與 .01 之間，主因更可能是估計量的 SNR。SUMMARY:12（結論 5）也說 KL 強度的貢獻還沒檢驗。
   - **裁決實驗：XM DDPO（β=9.03e-4，PR3）。** 若漂移約變為 3 倍，支持 KL 說；若仍小，支持 SNR 說。在 XM 結果出來前，兩種讀法都不能當結論。
   - T13（β=0，舊 runtime、單 seed）崩潰：ΔM3 −1.587、ΔFAD +16.2（REPORT:1701, :2094）。兩種讀法都能容納這個結果。
   - P1.2 的預測區間很可能不成立（T13 的 D100 ΔM3 −1.587，舊 runtime、單 seed；V20 值未查到，原反駁條件未觸發，REPORT:2094）。
2. 每座標步長：NFT 實測 $0.27$–$0.31\eta$；DDPO 只有模擬值 $0.26\eta$（實測待 R6）。步長看起來不是主因，但 DDPO 這一側尚未實測。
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
- **自由漂移 regime（$a(c)T\ll1$）：** 漂移 $\approx\rho\eta T$，與 $c$ 無關。【實證】c-sweep 中 $c=10^{-4},10^{-3},10^{-2}$ 的 FAD 為 14.59、14.52、14.71，形成平台（REPORT 第 4 部 §3，:1514–1527；T07–T09 為舊 runtime、單 seed），與這個預測一致。
- **平衡 regime（$c\gg c_{crit}$）：** $s_{eq}\propto1/c$。實測 $c\in\{.3,.6,1,3\}$ 的 ΔM3 冪次 $\alpha=1.02$（單 seed；u200 尚未平衡，見 M3）。
- **崩潰：** 自由漂移越過 M3 的峰值，因為 M3 對位移是非單調的。
  - c=.1：ΔM3 +0.197，但 FAD 11.8。
  - c=$10^{-4}$：ΔM3 −0.548。
  - 後期加速的時間與 LoRA 雙線性放大的預測（MATH §2，交叉點約 round 128）一致。
  - 【實證】P1a 的 centroid 為 1617 → 1370 → 900 → 581（r50–200），refdev 首次 ≥.05 出現在 r187。

---

## M2. 偏差 RM $r=r^*+b(x)$ 的漂移方向與速率

- **【定理】Stein：** $x\sim N(\theta,S)$ 時 $\nabla_\theta E[R]=S^{-1}\mathrm{Cov}(x,R)$，所以群組正規化 policy gradient 的期望方向是 $\nabla E[R]/\mathrm{sd}(R)$（以母體 sd；組內估計 sd 時僅在高斯線性 $R$ 下成比例）。MC $n=4\times10^5$ 對 FD 的最大誤差 0.005。
- **【定理】特徵斜率：** 線性 R、高斯 mean-shift 下，$\Delta f/\mathrm{sd}_f=(\mathrm{corr}(R,f)/\kappa^2)\,\Delta R/\mathrm{sd}_R$，其中 $\kappa^2$ 是 policy 可控的變異比例。每一步的方向中，「變暗」所佔的比例是 $\mathrm{corr}/\kappa$。MC 誤差 0.006。
- **【定理＋模擬】尺度不變：** 優勢對 $R\to aR+b$ 不變（誤差 $10^{-16}$），Adam 對 $g\to\lambda g$ 不變。所以 bias 的「大小」只透過 $\mathrm{corr}(R,e\cdot x)=\kappa_b/\sqrt{1+\kappa_b^2}$ 起作用：
  - $\kappa_b$ = 0.1 / 0.3 / 1 / 3 / 10 時，hack 方向佔漂移的比例為 0.11 / 0.30 / 0.50 / 0.67 / 0.87。
  - 真實方向的漂移相應被擠掉（16 seeds）。
- **【定理＋模擬】共享 vs prompt 特定：** 共享方向累積 $\propto T$，特定方向 $\propto\sqrt T$。共享方向的比例為 $Tc^2/(Tc^2+s^2)$，$c$=.2/.45/.6 時為 0.893/0.981/0.991，MC 誤差 $1.5\times10^{-4}$。**即使每步只有 20% 的變暗成分，200 步後位移有 89% 落在變暗方向。** 這是一個候選機制（玩具定理），與正式 test 上 100/100 prompt 的 centroid 下降（P1A:54）一致，但未直接檢驗。
- **【定理】帶 KL 的最優解：** 二次 $r^*$ 下 $\theta^*=(Q+\lambda I)^{-1}(Q(x^*-\mu_0)+\kappa e)$，hack 偏移為 $h=\kappa(Q+\lambda I)^{-1}e$。數值最佳化誤差 $9\times10^{-8}$。在「便宜方向」（$Q$ 很平）上 $h\approx\kappa e/\lambda$，所以 hack 與 $1/\lambda$ 成正比（呼應 M3）。
- **【實證】** within-prompt $\mathrm{corr}$(M3, centroid / HF / bandwidth) = −0.45 / −0.54 / −0.44（P1A:47）。$\Delta$centroid/$\Delta$M3 的中位數：
  - 1.5：−872 Hz
  - v1：−1085 Hz
  - P3E u100（R0 / R1 / R2）：−661 / −582 / −488（點估計，單 seed，無 CI）
  - s42 的 4 個劑量點（其中 3 點由與 c=1 的配對對比相加而得，共享量測誤差）Δcentroid/ΔM3 = −871 至 −882 Hz（單 seed、描述性）。跨 run 範圍 −592 至 −1027 Hz（含同 seed u600 的 −599／−689），所以「方向與劑量無關」只在 s42、u200 內成立，不能推廣。兩個純量投影成比例，也不代表參數或音訊空間中的方向相同。
  - 【近似】反推 1.5 Base within-prompt centroid 標準差的上界為 $875\times0.63/|\mathrm{corr}|$：點估計 corr = −0.45 給 1.2 kHz；corr 的 CI [−0.67, −0.20]（P1A:47）給 0.8–2.8 kHz（open request R1）。

## M3. Reward 梯度與 reference 梯度的交互：平穩點與劑量反應

- **【定理（sympy）】** $J=g\theta-q\theta^2/2-c\kappa\theta^2$ 的解為 $\theta^*=g/(2c\kappa+q)$。$\lim_{c\to\infty}c\,\Delta R=g^2/(2\kappa)$，$\lim c^2D=g^2/(4\kappa)$。$Q$ 為 0 的方向，偏移 $g/(2c\kappa)$ 在 $c\to0$ 時發散（$c=10^{-4}$ 時為 2000）。
- **【近似＋模擬】Adam 兩個 regime：** $E x_T=(\rho/k)(1-(1-\eta k)^T)$，$k=ck_1$。模擬誤差 ≤2%（n=2×10⁴）。$c_{crit}=1/(k_1\eta T)$。
- **【實證擬合】** D100、s42、LR 1e-4：
  - ΔM3 為 .528 / .310 / .196 / .051（c = .3 / .6 / 1 / 3）。
  - 冪次 $\alpha=1.02$（單 seed 4 點；只把 c=3 點的 prompt CI [+.029, +.073]（SUMMARY:101）傳遞下去，α 就落在約 0.86–1.27）。單參數 $1/c$ 定律的最大殘差 0.033。u200 尚未平衡：c=3 由 .051 長到 u600 的 .090/.100（REPORT:1537–1538）。
  - **外推失敗正好界定了 regime：** $1/c$ 定律預測 c=.1 時 ΔM3=1.66，實測 0.197；預測 c=$10^{-4}$ 時 1660，實測 −0.548。
  - ΔFAD 沿射線 $\approx2.65\,\Delta$M3（過原點），或 $0.057+2.50\,\Delta$M3。
  - c-sweep 的 FAD 以弱 c 平台（ΔFAD 7.90）正規化：c=.1 為 0.646，c=1 為 0.061。用抑制因子 $f(x)=(1-e^{-x})/x$ 反推，點估計為 c=1 時 $\tau=12$–21 round、$c_{crit}\approx0.06$–$0.11$。但 c-sweep 是單 seed，T07–T09 為舊 runtime（REPORT:1557–1558）；弱 c 的 run-to-run FAD SD 為 2.31（REPORT:1311），佔平台的 0.29，所以 c=.1 點只約束 $c_{crit}$ 到 0.04–0.8；c=1 三個 seed 的 ΔFAD 為 +.464 / +.288 / −.221，正規化值可能 ≤ 0。**結論：$c_{crit}$ 量級約 0.1，不確定度很大。**
- **衝突（保留）：** c=1 的 600 round 長訓練中 ΔM3 從 .196 成長到 .294，ΔFAD 從 .46 成長到 .86。c=3 也從 .051 長到 .090/.100。單一時間尺度 $\tau\le21$ 預測 u600 與 u200 相同，所以「平衡 regime」只是近似。**假說：** 存在兩個時間尺度，即高曲率方向快速平衡，加上平坦「便宜方向」的慢漂移。
- **預測 PR3：** XM NFT（$c=4.428\times10^{-3}$）的 $aT$ 只有 0.04–0.07，抑制因子 0.96–0.98。

## M4. Gradient SNR、MSE 與 KL、漂移幾何

- **【近似（小 $r$）＋模擬】**
  - 群組 std：$\mathrm{SNR}^2=PGc_G^2r^2$（MC 在每個 P 都持續低 2.1–2.7%，所以是近似）。
  - batch std：$\mathrm{SNR}^2=P(G-1)r^2$，在 $P\to\infty$ 時精確。raw batch std 會受 prompt 間變異輕微影響，MC 中 ≤5%。
  - MC（$n=2\times10^5$ batches，r=.3）在 P ≥ 4 時的最大相對誤差為 4.9%。
  - Phase 3 的 4×4 相對 Phase 2 的 1×4 SNR 提高約 **2.0–2.2 倍**（理論 2.17；MC 2.04–2.12，含 prompt 間變異時較低）。
- **【實證】** $E[A^2]=\rho_w$：R0 / R1 / R2 為 0.644 / 0.668 / 0.678（TS 的 `adv_e_a2`）。所以 policy 項相對 reference 項的權重差異只有 2–3%，**R1/R2 的差異不是來自優勢尺度**。
- **【定理＋MC】MSE 與 KL：**
  - 高斯 mean-shift 下，fixed-bank MSE $=\kappa_{fwd}|\Delta\mu|^2$，$\kappa_{fwd}=0.795$（MC 相對誤差 $8\times10^{-15}$）。
  - 終點 KL $=|\Delta\mu|^2/2$；DDPO 路徑 KL 因子 $\sum w_k(t/\mathrm{den})^2=0.791$，是終點的 1.58 倍（資料處理不等式）。
  - 噪音地板：$E\hat D=D+2s_v^2$，變異數為 $(8Ds_v^2+8s_v^4)/n$（MC 相對誤差 2.5%）。$s_v=.0092$ 時地板 $2s_v^2=1.7\times10^{-4}$，AR 的目標 $\delta=6.06\times10^{-4}$ 只有地板的 3.6 倍。
- **【定理＋模擬】Adam 等向化：** Adam 讓每個座標每步都移動約 $0.23\eta$，不論它的梯度尺度大小（【假設】忽略 LoRA B=0 初始化的早期非等向）。所以隨機遊走在輸出空間的增益是 $\mathrm{tr}(J^\top J)/P$，而相干漂移集中在敏感座標上。玩具中增益比 $\gamma=2.06$（P=3000，N=150）。
- **【近似】** 結合 P0-B.2 的分量，velocity 漂移比 NFT/DDPO 為 $(\gamma c_N+r_N)/(\gamma c_D+r_D)$，其中 $c$、$r$ 是 M1-D 每座標 Adam 模擬（`m1_ddpo_nft.py` part D，n = 20000 × 3 seeds）的相干漂移平方與隨機漫步變異。**模型輸入完整列出**：每步訊號 $\rho_{NFT}=.0694$、$\rho_{DDPO}=.0174$（線性高斯鏈導出）；LR $\eta_{NFT}=10^{-4}$、$\eta_{DDPO}=6\times10^{-4}$；reference／KL 拉力 $k_{DDPO}=26.9$（由 β = .04 的 KL 權重換成參數單位）、$k_{NFT}=0$（c = 1e-4 視為 0）；Adam $\beta_1=.9$、$\beta_2=.999$、eps 1e-8；$T=200$；以及等向增益 $\gamma$（相干分量相對隨機分量的輸出敏感度）。
  - $\gamma$ = 1 / 10 / 100 / ∞ 時：0.35 / 1.38 / 3.58 / 4.46。
  - 【實證】實測 4.1–10.0（fixed-bank r200 MSE：NFT .013–.032，DDPO .0029–.0034，SUMMARY:335／REPORT:1470）。
  - 本模型在任何 γ 下最多 4.46 倍。單 seed 看，s44（同 seed 3.3、brief 慣例 4.1）在上限內，s42／s43（10.9／6.9）超出。**Phase 2 Q1-0：run 層級差距的不確定度太大，無法裁決 4.46（依 NUMERICAL_AUDIT 排除 R04；小樣本 t 區間 [2.5, 19.1]）；但 Phase 2 Q1 的 L1 檢查顯示本模型的 $k_{DDPO}=26.9$ 與實測參數距離不符，所以本模型的機制已被否證，比值上限不再是有效的檢驗對象。** 差距本身還強烈依賴 timestep（t = .92 為 15–92 倍，t = .14 為 0.2–0.5 倍），見 Phase 2 Q1-5。
  - **預測 PR6：** DDPO 的 LoRA 參數漂移不小於 NFT（約 1.7 倍），但 velocity 漂移小 4–10 倍（open request R6）。

## M5. Mean vs Min ensemble

- **【定理】** $\min(z_1,z_2)=\frac{z_1+z_2}{2}-\frac{|z_1-z_2|}{2}=\text{mean}-\text{std}_2$，誤差 $4\times10^{-16}$。這裡 $\text{std}_2$ 是兩值的母體標準差（ddof=0）$=|z_1-z_2|/2$。**R2 就是 E2 取 $k=1$**；若 E2 用 ddof=1（`torch.std` 預設；E2 規格 NEXT_RESEARCH_PLAN_20261222.md:82 未指定），R2 對應 $k=1/\sqrt2$。
- **【定理（Clark 1961）＋MC $10^6$】** $\mathrm{Cov}(\min,f)=\mathrm{Cov}(z_1,f)\Phi(-a)+\mathrm{Cov}(z_2,f)\Phi(a)$，$a=(m_1-m_2)/s_d$，誤差 0.002。校準點（$m_1=m_2$）上，min 與 mean 的一階漂移方向**相同**；只有在 RM 開始系統性不一致之後才會分開，此時 min 跟著較低的那一個。
- **【定理＋MC】** 誤差相關為 $\rho$ 時，mean 的誤差變異為 $(1+\rho)/2$。min 多了偏差 $-\sqrt{(1-\rho)/\pi}$ 與額外變異 $(1-\rho)(1-2/\pi)/2$，誤差 0.0013。
- **【模擬】共享偏差的失效條件**（d=32，4×4，T=200，8 seeds）。M3 的 hack 偏差為 +0.6，第二個 RM 的偏差 $b_2$ 如下表：

| $b_2$ | 單 M3 hack 漂移 | mean | min |
|---|---|---|---|
| +0.6（同向） | 1.63 | 1.69 | 1.66 |
| 0（中立） | 1.63 | 1.23 | 1.02 |
| −0.6（反向，AB-like） | 1.63 | −0.06 | −0.03 |

  **ensemble 只有在第二個 RM 對 hack 方向有反向偏差時才有效。** 中立 RM 只把 hack 降到 63–76%，同向 RM 完全無效。
- **【實證】**
  - M3 +0.131（6 kHz）；AB z −0.517（6 kHz）／−0.698（4 kHz）（`expr4/phase3/docs/offline_report.md` 的 LPF 表）。表示對大幅低通，AB 是反向的。
  - 但 P3E u100 的 hack 斜率 R1/R2 相對 R0 只降到 0.88 / 0.74（點估計，單 seed VAL20，無 CI；比值不確定度約 ±50%），hack 候選 B2 的 AB 甚至 +0.25 / +0.62。
  - per-clip LPF 偏差的 Spearman 只有 −0.06 到 −0.13。
  - 推論：**在 policy 實際移動的局部鄰域內，AB 的反向偏差很弱**，接近表中「中立」那一列。
  - 預測 PR2：R1/R2 仍沿同一方向變暗。

## M6. Generator 先驗 × RM 偏差

- **【定理】**
  - $\frac{d}{d\epsilon}E_{p_0e^{\epsilon b}}[s]=\mathrm{Cov}_{p_0}(s,b)$，數值積分誤差 $5\times10^{-12}$。
  - 高斯先驗 $N(m,v)$ 加線性偏差時，漂移恰為 $\kappa v/\beta$，誤差 $2\times10^{-16}$：**先驗在偏差方向的變異越大，漂移越多。**
- **【定理】** 偏差區域 $B$：$p^*(B)/p_0(B)=e^{b_B/\beta}/Z$。$p^*(B)>1/2$ 若且唯若 $\beta<b_B/\log\frac{1-p_0}{p_0}$（15 組數值全部一致）。
- **【定理】** 共變異固定時，FD 對生成均值位移 $\delta$ 的變化為 $\Delta FD=2\langle\delta,\mu_b-\mu_r\rangle+|\delta|^2$，sqrtm 誤差 $2\times10^{-15}$。Base 與 reference 均值不同時，FAD 的變化是**一階**的：
  - 【模擬（玩具高斯，數值任意）】往 reference 移動 FD 先降（玩具中最多 −4.6），越過後再升。
  - 這與 s42 的 ΔFAD 對 ΔM3 呈線性（2.5–2.65；4 點、單 seed）一致。

## P0-C. v1 與 1.5 的耐受性：只能列為假說

| 假說 | 內容 | 現有資料能否分辨 |
|---|---|---|
| H1 shift | v1 的 shift 是 3（74% 的步落在 t>0.5），1.5 是 1。$w_k$ 與 $t/\sqrt{\mathrm{den}}$ 都依網格而變，所以有效步長不同 | 否。需要 shift 對齊的 v1 run（新 GPU，未排程） |
| H2 先驗質量 | v1 Base 較亮（+1139 Hz，但 v1 vocoder 上限約 16 kHz，不可比），偏差區域的先驗質量小，需要更多漂移（M6 定理） | 否。需要各 Base 池的 within-prompt centroid 分佈（R1、R2） |
| H3 FAD 幾何 | v1 Base 均值在 reference 的亮側，1.5 在附近，所以同樣變暗時 v1 的 FAD 降、1.5 的 FAD 升（M6 一階項） | 否。需要 VGGish 均值（R3） |
| H4 v1 動得少 | **不支持（弱）**：v1 的 Δcentroid −937／−883／−1108、ΔM3 +.75–1.06（REPORT 第 4 部 §9），與 1.5 s43/s44 的 −876／−648（SUMMARY:132, 134）同量級；但跨 backbone 頻譜不可比（REPORT:1829, :1865），參數/velocity 漂移也未量（R5） | 部分 |
| H5 post-training 混淆 | 【文獻】（LIT:161, :393）ACE-Step 1.5 本身用 DiffusionNFT 加內在 reward（注意力對齊分數）做過 post-training，但不清楚哪個公開權重包含這一步。1.5 可能已經「被推過一次」 | 否。查權重來源（文獻，不用 GPU） |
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
- **【定理】warm-up 變體**（`train_variant.py:376`，$d_s=\min(\frac{1+s}{10+s},.99)$）：要到 $s\approx890$ 才達到 .99，所以前 200 步的權重 $\propto s^8$（密度 $9s^8/n^9$），延遲恰為已走步數的 10%，ramp 比 ≈ **0.90**，初值殘留 $<10^{-10}$。**與 Phase 3 的設定完全不同，兩者不可互換。**
- **【模擬 vs 實證】** Adam 軌跡（每座標，無回復力）的 $\|\bar\theta-\theta_0\|/\|\theta-\theta_0\|$：
  - u50：ρ = 0 / 0.1 / 0.2 / 0.5 時為 .275 / .259 / .240 / .222。
  - 實測 9 runs 為 **.207–.238**，其中 4 個低於模型下緣 .22，.207–.217 甚至低於純 ramp 的 .218。實測偏低，與 raw 漂移 30→50 成長 38–75% 一致：軌跡介於 ramp 與加速之間。
  - 模型在隱含 ρ = 0.09–0.21 下給 u100 .39–.42、u200 .58–.60。
  - **預測 PR1：** P3E S5 的 EMA/raw 漂移比，u100 ∈ [.36, .43]，u200 ∈ [.55, .62]。這是模型值加 ±.03 的容忍帶（因為實測 u50 比模型低 .01–.04）。超出此帶即否證。
  - 【假設】軌跡模擬沒有回復力，但 Phase 3 用 $c_{ref}=1$。若 raw 漂移飽和，比值可能因為模型忽略的原因離開此帶。
- **過度保守還是只是延遲？**【近似】
  - u50 的 EMA 有 60.5% 的權重留在 $\theta_0$，這是 0.22 比值的主因（保守）。
  - 方向上沒有差異，比值符合同一軌跡的時間平均（延遲）。
  - 結論：**是延遲加初值殘留，不是方向不同。**
- **【實證＋近似】** P3E VAL20 s42 u100：raw ΔM3 為 +.121 / +.098 / +.086，EMA 為 −.010 / −.007 / −.014（REPORT:237–248）。
  - 若用 ramp 比 .372 × raw 預測，EMA 應為 .045 / .036 / .032。但 raw 是超線性成長，ramp 比不適用。
  - 改用實際歷史（u50 前約 0、u75 .040、u100 .121，線性內插）做 EMA 加權的線性反應：R0 預測 **+0.022**。扣掉 u5–u25 就已出現的 −0.01 系統偏移（當時約 95% 權重在 $\theta_0$，REPORT:258–264）後為 **+0.012**；實測 CI 上界約 +.002。差距很小。
  - 推論：凸反應與時間上的超線性成長**目前無法區分**。
  - 凸性檢驗（PR8）：EMA u200 ΔM3 $<\sum_s w_s\,$raw ΔM3$(s)-0.01$（用 S5 檢查點插值）。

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
  - 【文獻，未核實】文獻類比是 ODIN 與長度控制的 AlpacaEval（不在 LIT 中）。
- **Lagrangian / primal-dual：** $\max E[R]$ s.t. $E[f]\ge f_0-\epsilon$。對偶更新 $\lambda\leftarrow[\lambda+\eta_\lambda(f_0-\epsilon-E f)]_+$。KKT 平穩點滿足 $\nabla E R=-\lambda\nabla Ef$。
  - 失效模式：proxy 噪音造成過衝、$\lambda$ 振盪（$\eta_\lambda$ 要小），以及真品質與亮度相關時付出真訊號。
- **大小型方法**（c、LR、trust region、AR、grad-norm、EMA）：
  - 【近似】在 Adam 下它們都只改變位移沿方向 $\nabla E R/\|\cdot\|$ 的長度，**方向不變**。
  - 【實證】AR 也落在同一條曲線上（REPORT 第 4 部 §4，:1567–1616）。
- **E2：** 只有 2 個 RM 時，$k=1$ 就是 R2，不必另跑。只有 $k>1$ 或 ≥3 個 RM 才有新資訊。

**GPU pilot 排序：**
1. **E1 Lagrangian 頻譜約束**：直接針對觀測到的 hack 方向，玩具中效果最好，失效模式也清楚。
2. **FOA**：便宜，不需新超參數，只動優勢。
3. **E3 data-reg**：玩具效果中等；有 FAD 汙染的疑慮（訓練音檔分佈與 FAD reference 接近時）。
4. 低優先：AR 變體、grad-norm 平衡、trust region、2-RM 的 E2。
5. E5（獨立指標選檢查點）不需要 GPU，用現有檢查點先做（見 P2）。

### Pilot 設計（三項都排在現有 wave 27/28 之後；用 dev 集 D100，不碰 test100）

**Pilot A：E1 Lagrangian 頻譜約束 NFT**
- **RQ：** 對 per-prompt centroid 加約束，能否在 ΔM3 > 0 時保住 FAD？約束的下界錨定在 D100 reference 的 centroid（R4），而不是 Base：D100 reference 本來就比 Base 暗（tilt −21.2，REPORT:1422, :1427），用 Base 當錨點會懲罰正當的變暗。
- **H：** 在相同 ΔM3 下，ΔFAD 低於**同 seed、同時跑的 $\lambda\equiv0$ control**。
- **Baseline／Control：** 每個 seed（含複驗的 s43/s44）各跑一個 $\lambda\equiv0$ control（c=.3，同程式路徑、同時、同節點類型），排除 runtime 漂移與 seed 變異。現有 s42 dose 射線只作參考，不作判準，因為 c=1 單點跨 seed 的 ΔFAD 就有 +.464 / +.288 / −.221。
- **指標：** D100 上的 ΔM3、ΔFAD、Δcentroid、CLAP、AB。
- **成功：** 以下同時成立：
  - ΔM3 ≥ .2；
  - 與同 seed control 在相同 ΔM3（用 control 的檢查點內插）比較，ΔFAD 低 ≥ .35，約等於 c=1 跨 seed 的 FAD SD；
  - centroid 不低於 D100 reference 的 centroid（R4）；
  - CLAP 不低於同 seed control −.01。
- **停止：** $\lambda>100$、或 u200 時 ΔM3 < .1、或 centroid 反向超過 +10%（過衝）。停止時記為負面結果。
- **GPU-h：** 每 run 約 0.7 h 訓練＋0.5 h 評估 = 1.2 h。s42 pilot＋control 為 2.4 h。複驗時每個 seed 都要方法 run 加自己的 control。
- **Gate：** s42 達成功標準才開 s43/s44。

**Pilot B：FOA NFT**
- 與 Pilot A 共用每個 seed 的 control。
- **H：** $\Delta$centroid/$\Delta$M3 比同 seed control 改善 ≥ 30%，且 ΔM3 ≥ .2。不用絕對門檻：現有 run 不做任何介入就已散佈在 −592 到 −1027 Hz（M2）。
- 停止、gate 與 A 相同。另一條停止條件：ΔM3 < .1，表示 proxy 殘差化移除了全部訊號。
- **GPU-h：** s42 pilot 1.2 h（共用 control）；複驗每個 seed 1.2 h。

**Pilot C（條件式）：E3 data-reg**
- 只有在 A 與 B 都失敗時才做。
- 需要先在 CPU 上確認訓練音檔與 FAD reference 的重疊。
- **GPU-h：** pilot 1.2 h。

**總計：** 確定 3.6 GPU-h（s42：A＋B＋共用 control）。條件式：s43/s44 複驗每個 seed 最多 3.6 h（A＋B＋control），共 7.2 h；Pilot C 1.2 h（共用 s42 control）。條件式最多加 8.4 GPU-h。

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
| PR1 | P3E S5 的 EMA/raw 漂移比：u100 ∈ [.36, .43]，u200 ∈ [.55, .62]（容忍帶，見 P1-B；假設無回復力飽和） | 超出範圍 | **wave 27 主線（P3E S5）** |
| PR2 | R1/R2 的 $\Delta$centroid/$\Delta$M3 在 −400 到 −750 Hz/單位，即與 R0 同方向，斜率差 ≤35% | R1 或 R2 在 ΔM3 > .1 時 centroid 不降 | **wave 27（R1/R2 test100 u200）**、F3/F4 |
| PR3 | XM NFT（c = 4.428e-3）崩得像 formal：FAD ≥ 13.6（5090 D100）、centroid ≤ .6 × Base。XM DDPO（β = 9.03e-4）的相干漂移約為 formal DDPO 的 3 倍，可能出現類似 T13 的退化。XM DDPO 同時裁決 P0-B 的「KL 為主」與「SNR 為主」 | XM NFT 的 ΔFAD < +4 且 centroid ≥ .8 × Base | XM run（YAML 已存在，若有排程） |
| PR4 | v1 DDPO（V1C/D/E）：\|ΔM3\| ≤ .2；velocity 漂移 ≪ v1 NFT；若 ΔM3 可測，斜率在 −900 到 −1400 Hz | v1 DDPO 的 ΔM3 > .4 或 FAD 退化可與 NFT 相比 | **wave 27b（v1 DDPO）** |
| PR5 | wave 28 SFT：formal NFT 斜率在 −600 到 −1100 Hz；SFT DDPO 的 \|ΔM3\| ≤ .15；SFT R1 的斜率 ≥ .65 × SFT R0 | SFT NFT 的 ΔM3 > .3 但 centroid 不降 | **wave 28** |
| PR6 | DDPO 的 LoRA 參數漂移 ≥ NFT formal（約 1.7 倍），但 velocity 漂移小 4–10 倍 | DDPO 參數漂移 < .5 × NFT | open request R6（不用 GPU） |
| PR7 | v1 R0/R1（F3/F4，P3E recipe）的 EMA/raw u50 ∈ [.20, .28]，與 backbone 無關 | 超出範圍 | **F3/F4** |
| PR8 | EMA u200 ΔM3 $<\sum_s w_s\,$raw ΔM3$(s)-0.01$（S5 檢查點插值；凸反應檢驗） | EMA u200 ΔM3 ≥ 該值 | **wave 27 主線（P3E S5）** |

## Open requests（需要叢集數字，本軌道不碰叢集）

- **R1：** X06 Base 池的 within-prompt centroid 標準差，以及 corr(M3, centroid)。用來檢驗 M2 的上界（0.8–2.8 kHz；點估計 1.2 kHz）。
- **R2：** v1、1.5、SFT 各 Base 池的 centroid 分佈（H2）。
- **R3：** VGGish 嵌入均值：各 Base、各 FAD reference（H3、M6 一階項）。
- **R4：** D100 reference 的 centroid（Pilot A 的約束錨點）。
- **R5：** c=1 與 v1 run 的 fixed-bank 漂移。（Phase 2：仍未解決；c=1 與 v1 的 B3 檔案沒有 bank velocity MSE。）
- **R6：** formal DDPO/NFT 的 LoRA $\|\theta-\theta_0\|$ 與每步 update norm（PR6）。（Phase 2 已解決：見 Q1-A，PR6 命中。）
- **R7：** r200 時 LoRA B 的 RMS（雙線性放大）。（Phase 2 已解決：見 Q1-A；雙線性假說被否證。）
- **R8：** P3E u101–200 的訓練 log（PR1、PR8）。
- **R9：** 1.5 公開權重是否包含 NFT post-training（H5，文獻）。

## E1–E5 支持與反對

- **E1 Lagrangian 頻譜約束——支持（排第一）。** 它會改方向，玩具中 $h/q$ 從 0.95 降到 0.10。失效模式是 proxy 噪音造成過衝，以及真品質偏亮時要付出代價。對策：約束下界錨定在 D100 reference 的 centroid（R4）並加容忍度，對偶步長要小。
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

---

## Phase 2：缺失因素與模型階梯

（2026-12-22 第二階段。本節的實證數字來自實驗室 CPU 上唯讀讀取的 checkpoint：`expr4/math_analysis/real/drift_geometry.py` 讀每個 run 的 `checkpoints/round_XXX/state.pt`（LoRA 與 AdamW 動量），`real/extract_b3.py` 把既有 B3 診斷 JSON 濃縮成 `real/data/*.csv|json`。完整階梯與記分表見下方 Q1–Q3 小節。）

### Q2-pre. 預註冊預測（寫於 XM、REG、V1D 結果出來之前；本小節先 commit，之後不改）

符號：$d=\lVert\theta_{200}-\theta_0\rVert$（LoRA 參數距離），$d_n^2=c_n\,\eta^2 T N$ 是 AdamW 在純雜訊梯度下的隨機漫步距離（$c_n(200)=1.027$，MC，見 Q1），$Y$ = 固定 Base bank 上 r200 的 velocity MSE（B3 定義），$\bar\kappa$ = checkpoint 動量的平均一致性 $|\hat m|/(\sqrt{\hat v}+\epsilon)$（白雜訊值 0.184），seg-cos = 相鄰 50 輪位移的 cosine。formal DDPO 的 $d^2/d_n^2=0.75$–$0.77$（5 個 seed）。

| run | 雜訊地板假說（L4：Adam 隨機漫步＋相干部分）預測 | KL 拉力為主假說預測 | 判讀 |
|---|---|---|---|
| XM DDPO（β = 9.03e-4，s42–44） | KL 回復率降為 1/44，收縮因子由 .75 → ≈ .99：$d\in[19.5,21.9]$；$\bar\kappa\in[.16,.23]$；seg-cos < .10；$Y\in[.0035,.0045]$ | 相干漂移 ×3.2（Phase 1 M1-D）：$\bar\kappa>.25$、seg-cos > .2、$Y>.01$，可能出現 T13 式退化 | 兩組區間不重疊；落在左欄支持「DDPO 缺的是訊號，不是被 KL 拉住」 |
| XM NFT（c = 4.428e-3） | 與 formal NFT 同類崩潰：$d\in[5.5,8.6]$；$\bar\kappa>.25$；seg-cos ∈ [.25,.60]；$Y\in[.013,.035]$ | 同左（Phase 1 PR3） | 只檢驗 reference 劑量模型，不分辨兩假說 |
| REG DDPO mse（KL 換成均勻 velocity MSE，c = 4.428e-3） | 同平均強度 → $d^2/d_n^2\in[.70,.85]$，$d\in[16.9,18.6]$；$Y\in[.0025,.0045]$ | 若 KL 的 timestep 分布是主因：$Y$ 的 per-timestep 分布改變（$j=43$ 上升、$j=4$ 下降） | 第二欄只能用 per-timestep $Y$ 檢驗 |
| REG NFT wmse（$c_k\propto w_k$，平均 1e-4） | 仍是弱 reference：$d\in[5.5,8.6]$，$Y\in[.013,.035]$，$\bar\kappa>.25$ | 同左 | — |
| REG 重現組（ddpo_kl、ddpo_wmse、nft_mse） | 重現 formal：DDPO $d\in[17.3,17.9]$；NFT $d\in[5.5,8.6]$ | 同左 | 實作等價檢查 |
| V1D DDPO（ACE-Step v1，η 6e-4、β .04、200 輪） | $N_{v1}$ 用實測參數數；若 $N=7{,}864{,}320$，$d_n=24.1$，$d\in[18.7,23.5]$（收縮因子 .60–.95）；$\bar\kappa\in[.16,.23]$；seg-cos < .10；與 v1 NFT 位移的 cosine \|·\| < .02 | 若 v1 的梯度帶有較多相干訊號（P0-C 的一個假說）：$\bar\kappa>.25$ 且 $d^2/d_n^2>.9$ | v1 的 $Y$ 尺度（$a_n$）與 1.5 不同，不做跨 backbone 的 $Y$ 預測 |

計分規則：每格預測區間命中記 1、未命中記 0；任何一欄若有 ≥ 2 個 run 未命中，該假說在記分表中降一級。結果出來後填在 Q2 記分表，不回頭改本表。

### Q1-0. 先量實測差距本身的不確定度（在任何模型之前）

程式 `expr4/math_analysis/q1_gap_uncertainty.py`（B = 20000，seed 0，約 35 秒），資料 `real/data/b3_items.csv`。

- **【實證】bank 的結構。** 9 個 cell（NFT R03/s43/s44；DDPO formal/R04/s43–s46）在 r200 用的是**同一個** bank（cohort hash 相同）：4 個 prompt × 4 個 clip × 4 個 timestep = 64 個值，所以所有比較都是配對的。（NUMERICAL_AUDIT A3 寫「2 個 prompt × 4 個 clip」，與 B3 JSON 實際內容不符；JSON 中是 4 個 prompt。A3 的「2」可能來自 B3 YAML 的 `replay_prompts: 2`；`n_prompts` 為 4。NUMERICAL_AUDIT 本身不在本軌道修改，需由主 session 更正。）
- **【實證】每個 run 的 Y（r200，兩階段 cluster bootstrap 95% CI）：**

| run | Y | 95% CI | 最大單一值佔總和 |
|---|---|---|---|
| NFT s42（R03） | .0316 | [.0271, .0363] | 7.7% |
| NFT s43 | .0234 | [.0208, .0259] | 7.0% |
| NFT s44 | .0130 | [.0114, .0153] | 9.0% |
| DDPO s42 formal | .00289 | [.00270, .00313] | 3.9% |
| DDPO s42 R04 | .0200 | [.0033, .0578] | **52.6%** |
| DDPO s43 / s44 / s45 / s46 | .00340 / .00393 / .00274 / .00255 | 各 ±7–8% | 2.7–4.2% |

  R04 由少數 item 主導（前三大 .674／.249／.122 佔 82%；r100 時最大值只有 .005）；R04 的 B3 cell linearity FAIL（.107 > .05），fp32 重驗 PENDING（NUMERICAL_AUDIT）；用 item 中位數時 R04/formal 只有 1.30，用 10% 截尾平均是 1.35。其他 8 個 run 的 bank 抽樣誤差只有 ±7–15%。

- **【實證】差距的各種定義（點估計，cluster 95% CI；P 是 bootstrap 中 < 4.46 的比例，只含 bank 抽樣，不是機率）：**

| 定義 | s42 | s43 | s44 |
|---|---|---|---|
| 同 seed 配對 NFT_s / DDPO_s | 10.9 [9.5, 12.1] | 6.9 [6.1, 7.7] | **3.3 [2.9, 4.1]**（P = .999） |
| brief 慣例（÷ DDPO s42、s43 平均 .00315） | 10.0 [8.6, 11.3] | 7.4 [6.7, 8.1] | 4.1 [3.7, 4.8]（P = .86） |
| ÷ 5 個 β .04 DDPO seed 平均（.00310） | 10.2 [8.6, 11.7] | 7.5 [6.7, 8.4] | 4.2 [3.7, 5.0]（P = .78） |
| ÷ DDPO s42、s43、R04 平均（敏感度：含 R04，不列入結論） | 3.6 [1.3, 10.9] | 2.7 [1.0, 7.7] | 1.5 [0.6, 4.5] |
| 10% 截尾平均（同 seed） | 7.8 | 5.0 | 2.3 |

  run 層級：3 個 NFT seed / 5 個 DDPO seed（依 NUMERICAL_AUDIT 的既定規則排除 R04：同 seed replicate，且其 B3 linearity FAIL .107）。seed＋bank 的 bootstrap 給 7.3 [4.4, 10.6]，但 3 個 seed 的 bootstrap 會低估 seed 間變異（只有 10 種重抽組合），所以以 log 尺度的小樣本 Welch t 區間為準：幾何平均比 **6.9 [2.5, 19.1]**（df 2.4，單側 t 的 P(< 4.46) = .11）。（敏感度分析：若把 R04 當作第 6 個 run，bootstrap 給 3.8 [1.1, 10.1]；R04 不是獨立 seed，不列入結論。）同 seed 比值的幾何平均 6.3 [5.6, 7.1]（只含 bank 抽樣，不含 seed 變異）。

- **【實證＋近似】NFT s42 用哪個 replicate。** 只有 R03 有 bank 值。formal s42 與 R03 同 seed、同資料順序，r200 位移 cosine .906，距離 8.466 對 8.364；用 Q1 L4 的相干分量換算，Y 比為 1.03。4 個同 seed run 的 log 值相差 ±14%。這一項造成的不確定度小於 seed 間差異。
- **結論（照實寫）：**
  1. 單一 seed 的差距在 bank 抽樣誤差內是確定的：s42、s43 超出 4.46，s44 在 4.46 以下。
  2. **run 層級差距無法裁決 4.46**（小樣本 t 區間見上一條）。但 4.46 是 M1-D 在 $k_{DDPO}=26.9$ 下的上限，而 Q1 的 L1 參數距離檢查顯示這個 $k$ 與資料不符（漫步收縮預測 .149，實測 .743–.762；預測 DDPO $d=7.96$，實測 17.46–17.68）。**所以 Phase 1 模型的比值上限沒有被 run 層級差距否證，但它的機制輸入（等向 KL 拉力 $k=26.9$）被參數層級資料否證；「缺失因素」的問題改寫為：M1-D 的哪個輸入錯了（見 Q1、Q2）。** 量測到的 velocity 差距是否超出「Adam 雜訊＋相干漂移」模型所允許的範圍，仍未決。
  3. 差距的大小隨統計量（平均 vs 截尾）、DDPO 對照組（是否含 R04）與 seed（3.3–10.9）變化，也隨 timestep 劇烈變化（Q1-5）。因此下面的階梯不以「7.4–10 倍」為目標，而以量得準的 run 層級量為目標。

### Q1. 模型階梯（擬合 s42，驗證 s43/s44）

程式 `expr4/math_analysis/q1_ladder.py`（約 20 秒），結果 `results/q1_ladder.json`。

- **目標。**
  - (a) 每個 run 的 r200 bank $Y$（主要；測試集 = NFT s43、s44 與 DDPO s43–s46，共 6 個 run）；
  - (b) 同一批 run 的 r50、r100 $Y$（次要，檢驗時間外推）；
  - (c) 不需擬合、量得準的 run 層級量：$d$、$d^2/d_n^2$、動量一致性 $\bar\kappa$、相鄰段 cosine。
- **擬合集。** 只用 s42（NFT R03、DDPO formal）的 r200。
- **保留規則。** 寫在程式開頭，在比較各階之前定下：主要測試誤差（$|\ln(\text{pred}/\text{obs})|$ 的平均）至少降 0.02；或次要誤差至少降 0.05，且主要誤差升幅不超過 0.02。【註】規則是在看過 L2b 與 L4 的粗略手算之後才寫下的，不算完全盲。

| 階 | 加入的假設 | 樣本內（s42） | 樣本外（主要／次要） | 決定 |
|---|---|---|---|---|
| L1 一維解析（Phase 1 M4-D，$\gamma\to\infty$） | 單一座標，輸入為 ρ、η、k、Adam、T | 比值上限 4.46，對 s42 的 ln 誤差 −0.90 | 比值：s43 −0.43、s44 +0.30。**參數距離檢查**：預測 DDPO $d=7.96$，實測 17.46–17.68；NFT 預測 4.69，實測 5.68–8.36；NFT c=1 預測 1.23，實測 3.64–3.66。KL 收縮：M1-D 為 .149，實測 .743–.762 | 捨棄（等向 $k$ 與資料不符） |
| L2 多維線性、等向，$Y=a\,d^2$（兩法共用 $a$） | 輸出敏感度與方向無關 | ±1.94 | 1.84／1.16；預測比值 0.10–0.23（方向相反） | 捨棄 |
| L2w 權重空間等向，$Y=a\lVert BA-B_0A_0\rVert_F^2$ | LoRA 雙線性（$B_0=0$ 時 ΔA 看不見） | ±2.21 | 2.13／1.31 | 捨棄。**雙線性假說被否證**：DDPO 的 $\lVert\Delta W\rVert^2$ 為 88.8–93.5，NFT 只有 4.4–12.6 |
| L2b 各法各自的敏感度 $a_m$ | 描述性，沒有機制 | 0（恰好識別） | .162／.804；$a_{NFT}/a_{DDPO}=48.5$ | 保留（作為描述性基準） |
| L3 隨機模型，SGD 尺度（梯度共變異決定位移） | 位移 ∝ 實測梯度大小 | — | 實現的參數距離比 SGD 上界大 $10^{4.0}$–$10^{5.0}$ 倍 | 不適用（AdamW 的更新與梯度尺度無關，結果由構造決定）；含梯度共變異且經 Adam 預條件的模型見 L3b |
| L3b 隨機模型，經 AdamW 預條件、座標異質（目標：參數層級） | 每座標雜訊尺度取自 checkpoint 的真實 exp_avg_sq；eps 使 $\sqrt{\hat v_i}\lesssim\epsilon$ 的座標幾乎不動；每座標訊號以超額一致性 $s_i^2=(u_i^2-b)/(1-b)$ 估計。純雜訊預測 $d^2/d_n^2=\overline{E_i[(\sqrt{\hat v_i}/(\sqrt{\hat v_i}+\epsilon))^2]}/.980$（r50–r200 平均；.980 是白雜訊 MC 本身含的 eps 收縮），無擬合常數；審查後事後提出，是 run 內一致性檢查 | — | $d^2/d_n^2$ 的平均 \|ln 誤差\|：1.5 DDPO（5 seed＋同 seed replicate R04）由白雜訊地板的 .281 降到 **.021**（預測 .766–.777，實測 .743–.762，6 個全部偏高 0.6–3.9%）；V1D 由 .336 降到 .208，且低估（.60 對 .72、.59 對 .85；s44 只到 r150：.56 對 .59） | **保留**（參數層級；1.5 DDPO 吻合到幾 %（Phase 3：此吻合是抵消，見 P3-2a），V1D 不吻合；不處理 $Y$：跨座標共變異經 Jacobian 進入函數空間，未建立） |
| **L4 AdamW 雜訊地板＋相干分量** | $d_n^2=c_n\eta^2TN$（MC，真實 β1/β2/eps/wd），$d_c^2=d^2-d_n^2$，$Y=a_cd_c^2+a_nd_n^2$，兩法共用 $a_c$、$a_n$ | 0（恰好識別）；$a_c/a_n=57.6$ | **.164／.673**；比值預測 s43 9.98（實測 6.88）、s44 3.89（3.32）。r200 預測只有 DDPO s45 落在 bank CI 內 | 暫時保留（依次要規則；對 15 列 DDPO 與 L2b 代數相同，只靠 4 列 NFT 早期資料） |
| L4h 重尾雜訊（每輪尺度 lognormal、t3、timestep 混合） | 雜訊分布非高斯 | $c_n(200)$ 為 1.00–1.06 | .163–.166 | 捨棄（無改善） |
| L5 timestep 加權 | 每個 timestep 各自的 $a_c$、$a_n$（8 個常數） | — | 加總後與 L4 **代數上完全相同** | 不影響總體擬合；但**目標本身**強烈依賴 timestep（Q1-5） |
| L6 off-policy | 舊樣本、θ_old 落後 | — | DDPO $\rho\equiv1$、clip 從不 bind；NFT 的 old-policy 衰減時程在各 seed 都相同 | 未加入（無法識別） |
| L7 非線性 | 相干方向上 $Y\propto d_c^{2+p}$，$p$ 由 s42 軌跡決定 | $p=0.06$ | .169／.656 | 捨棄（次要只降 .017） |

**階梯的結論。**
- **【實證】** 等向的模型（L1 的 $k$、L2、L2w）都被量得準的 run 層級量否證。
- **【近似＋實證】** L4 對 DDPO 與 L2b **代數上相同**（所有 DDPO run 的 $d^2<d_n^2$，相干項被截成 0，$a_n$ 就是 DDPO 自己的敏感度），所以 L4 的新內容只有一句可檢驗的話：「NFT 的雜訊部分有 DDPO 的敏感度」。它的保留只靠 4 列 NFT 早期資料（s43／s44 的 r50、r100），且保留規則是在手算 L2b 與 L4 之後才定的；應讀成「與資料相容的重新參數化」，不是兩法的統一機制。
  - 「DDPO 的大參數距離幾乎全是 AdamW 雜訊漫步」這一點，可由 $d^2/d_n^2$ 與 $\bar\kappa$ 獨立檢驗（下節），不靠 $Y$；
  - 但 L4 對 $Y$ 的樣本外預測（平均誤差約 18%）並不比描述性的 L2b 好，殘差也大於 bank CI（L2b 有 2/6 個測試 run 落在 bank CI 內，L4 為 1/6）；
  - **DDPO 的 $Y$ 在 5 個 seed 間差 1.54 倍（CV .16），而 $d$ 只差 1.3%**，沒有任何一階解釋這個 seed 間變異。
- 沒有任何一階同時解釋 NFT 的跨 seed 變異與 DDPO 的跨 seed 變異。這本身是實證結果。

### Q1-A. checkpoint 中的 AdamW 狀態（真實動量，不是梯度）

`drift_geometry.py` 讀 r50/100/150/200 checkpoint 的 `exp_avg`、`exp_avg_sq`、`step`、betas、eps、lr、wd（全部 run 的 betas = (.9, .999)、eps 1e-8、wd .01，與 config 一致）。

| run | $d$ | $d^2/d_n^2$ | $\bar\kappa$ | 每步 rms / η | 梯度 rms | 相鄰段 cos | 模組 PR（/192） |
|---|---|---|---|---|---|---|---|
| DDPO s42–s46（5 seed） | 17.46–17.68 | .743–.762 | .165–.222 | .215–.289 | 1.1–1.2e-6 | −.02–.09 | 137–157 |
| DDPO s42 R04 | 17.68 | .762 | .209 | .302 | 1.2e-6 | .02–.05 | 150 |
| NFT c1e-4 s42（formal／R03） | 8.47／8.36 | 6.29／6.14 | .665／.649 | .82 | 7–8e-5 | .26–.55 | 79–81 |
| NFT c1e-4 s43 | 8.02 | 5.64 | .279 | .35 | 3.4e-5 | .44–.58 | 76 |
| NFT c1e-4 s44 | 5.68 | 2.83 | .323 | .42 | 1.1e-5 | .27–.34 | 133 |
| NFT c=1（η 1e-4）s43／s44 | 3.64／3.66 | 1.16／1.18 | .173／.167 | .22 | 6–9e-6 | −.17–.29 | 164–167 |
| NFT c=1（η 4e-5）s43／s44 | 2.12／1.75 | 2.46／1.68 | .184／.222 | .23–.28 | 5–8e-6 | .13–.57 | 155–160 |

白雜訊 MC 參考值：$\bar\kappa=.181$，每步 rms .227η，$c_n(50/100/150/200)=1.19/1.08/1.05/1.035$。

- **【定理（大綱）＋MC】AdamW 的雜訊地板。**
  - 梯度為零均值、各座標平穩變異 $\sigma^2$ 時，$\sum_{t\le T}m_t=\sum_sg_s(1-\beta_1^{T-s+1})$，且 $\hat v_t\to\sigma^2$。所以 $\theta_T-\theta_0\approx-\eta\sum_sg_s/\sigma$，$E\lVert\Delta\theta\rVert^2\approx\eta^2TN$，與梯度大小無關。
  - 有限 $T$ 與 $\hat v$ 的隨機性由 MC 修正：$c_n(200)=1.035$（白雜訊）；重尾變體為 1.01–1.06。
  - 動量造成步與步之間相關，持續因子 $(1+\beta_1)/(1-\beta_1)=19$，正好抵消每步只有 .227η 的效應：$.227^2\times19\approx1$。
- **【實證】DDPO 的參數漂移與 AdamW 雜訊地板一致（短 24–26%，見下）。**
  - 5 個 seed 的 $d^2/d_n^2$ 都在 .743–.762（全距 2.6%）。
  - $\bar\kappa$ 與每步 rms 都在白雜訊值附近。若以均勻 SNR 讀 consistency 曲線，SNR ≤ .15；但這個解析度分不出 $\rho=.017$ 與 0。單一 checkpoint 的 $\bar\kappa$ 取決於最後約 10 輪的梯度尺度；5 seed 的 .165–.222 遠大於白雜訊抽樣誤差，應與 MC 每個實現的分布（含每輪尺度變異）比較。
  - 相鄰 50 輪位移幾乎正交（cos ≤ .09）。
  - DDPO 的梯度 rms 比 NFT 小 9–73 倍，每座標步長卻比 NFT 大 1.6–4.9 倍（r200 單一時刻的 Adam 狀態）。**梯度大小不等於 AdamW 的實際更新。**
- **【實證】DDPO 的漫步比 AdamW 白雜訊地板短 24–26%（$d^2/d_n^2$ = .743–.762），審查時來源未識別；M1-D 的等向拉力（$k=26.9$）會縮到 15%，與資料不符。**（**Phase 3 撤回**：L3b 漏掉梯度尺度上升造成的 $\hat v$ 落後放大，約 ×1.3；經校準重播後實測 $d^2$ 仍短約 25%。見 P3-2a） 較弱的等向拉力（約 M1-D 的 1/11）即可產生 .75，未被排除；KL 只是候選之一。審查後補做的量測（Q1-A3）給出事後提出、無擬合的非 KL 候選：AdamW 的 eps 使 $\sqrt{\hat v}$ 接近 eps 的座標少走，預測與實測相差幾 %（校正 MC 的 eps 後 6 個 run 全部偏高 0.6–3.9%）。所以這 24% 在幾 % 的近似誤差內不需要拉力即可解釋（事後提出），留給 KL 或其他額外收縮的空間約 ≤ 4%；KL 是否另有貢獻仍待 XM 檢驗（數字預測見 XM_EPS_PREREG.md）。XM DDPO 的 $d$ 可直接檢驗：若 $d$ 仍約 17.6，24% 不是 KL 造成。NFT c=1 的 reference 係數（以 matched-strength 換算）是 DDPO 平均 KL 權重的 225 倍，但其 $d^2/d_n^2=1.16$–$1.18$ 混有相干分量（相鄰段 cos 到 .29），雜訊部分是否縮短**無法從現有資料分離**；且 AdamW 下有效拉力取決於 reference 梯度相對 policy 梯度的比例（NFT c=1 的梯度 rms 為 DDPO 的 5–8 倍），不是係數本身。
  - 【假說】reference／KL 拉力只作用在一個小的、輸出敏感的子空間（非等向回復），所以總參數距離幾乎不受影響。這是 M1-D 等向 $k$ 為何錯的一個可能解釋，但不是唯一的（較弱的等向拉力、eps，見 Q1-A3）。（**Phase 3**：後半句不成立；額外收縮遍及所有 16 組，集中在 v／o 的只是 β 依賴的部分。見 P3-2b）
  - 梯度尺度在訓練中略升（.0011 → .0015），所以那 24% 不是 $\hat v$ 落後造成的（落後讓漫步變長，並使 L3b 低估約 30%；見 P3-2a）；eps 的解釋見 Q1-A3。
- **【實證】方向。**
  - 同 seed 的 NFT 與 DDPO 位移 cosine 為 −.008 到 −.002（參數空間），權重空間 |cos| < .003：兩法往正交方向走。
  - 同 seed 的 replicate 則高度相關：NFT formal vs R03 為 .906，DDPO formal vs R04 為 .664，NFT c1e-4 vs c=1 為 .51–.71。所以「雜訊漫步」大部分由 seed 的取樣雜訊決定，可重現；它只是與 reward 訊號無關，並不是不可重現。
- **【實證】LoRA A/B。** DDPO 的 $\lVert\Delta A\rVert$ 12.1–12.4 與 $\lVert B\rVert$ 12.4–12.7 相近；NFT 的 $\lVert\Delta A\rVert$ 4.7–7.2 大於 $\lVert B\rVert$ 3.2–4.5。R7（r200 時 B 的 RMS）：【近似，假設 $N_B\approx N/2$】DDPO 約 $7.5\times10^{-3}$，NFT 約 $1.9$–$2.7\times10^{-3}$。
- **【定理】優勢不可能重尾。**
  - 以母體 std 正規化時 $\sum_iA_i^2=G$（忽略 eps）且 $\sum_iA_i=0$。由 Cauchy–Schwarz，$\sum_{i>1}A_i^2\ge A_1^2/(G-1)$，所以 $A_1^2\le G-1$，$|A_i|\le\sqrt3=1.732$（G = 4）。
  - 實測最大值 1.728–1.732，峰度 1.75–1.85（每個 run 800–2400 個）。clip 5.0 永遠不會作用。
  - 因此「優勢分布的重尾」不可能是缺失因素；梯度的重尾可能來自 score 的 timestep 尺度或樣本間的 score 大小差異（timestep 部分已含在 L4h，無影響）。
- **【模擬→實證，無擬合】相鄰段 cosine 檢查。** 若相干方向固定，L4 分解給出 $\cos\le c_kc_{k+1}/(S_kS_{k+1})$，其中 $c_k^2=S_k^2-n_k^2$，$n_k^2$ 取 MC 的段雜訊。
  - DDPO 預測 0，實測 −.02–.09。
  - NFT s42／s43 在 r100、r150 的預測與實測相差 .01–.07（例：s43 為 .49/.48、.57/.58）。r200 實測（.44–.55）低於上界（.70–.73），表示後期方向在轉。
  - NFT s44 的第一段與 c=1 的 run 實測 cos（≤ .34）高於預測的 0，表示早期雜訊被 MC 高估，或 c=1 run 帶有小的相干分量。
  - 判讀：**定性支持，有可見的失敗**。
- **【近似】敏感子空間的有效維度。** 若 DDPO 位移是等向隨機方向，則 $Y\propto\chi^2_k$，$k\approx2/\mathrm{CV}^2\approx70$（CV .16；bank 誤差 CV ≈ .04 可忽略）（CV 由 5 個值估計；ddof=1 時 CV .18、k ≈ 61；95% CI 約 k ∈ [7, 170]）。這只是產生假說的量級估計。
- **PR6 檢驗：參數部分命中**（預測約 1.7 倍，實測 2.1–3.1 倍，否證條件 < .5 倍）；velocity 部分不是新預測（Phase 1 已知），且 s42（10.9）與 s44（3.3）落在 4–10 之外。

### Q1-A3. 審查後補充：AdamW 狀態的逐座標分布（eps 主導座標）

起因是審查 M4：V1D 的 $\bar\kappa$（.127／.143）低於所有雜訊 MC 變體（≥ .175），審查建議檢驗「一部分座標幾乎不更新」。程式 `real/adam_state_probe.py`，在實驗室 CPU 上執行（2 核、≤ 3 GiB、nice 19，唯讀既有 state.pt，18 個 run × r50–r200，約 130 秒；XM、REG 刻意排除，待其預註冊預測計分）。輸出 `real/data/adam_state_probe.json`。

- **【定理】（條件：global gradient clipping 不作用——本研究 max_grad_norm 1.0、梯度範數 ≤ .043，從不作用）** 給定各座標的梯度序列，AdamW 的 $\Delta\theta_i$ 只取決於座標 $i$ 自己的序列（動量、二階矩、decoupled wd 都逐座標）。所以 $\lVert\Delta\theta\rVert^2=\sum_i\Delta\theta_i^2$ 只取決於各座標梯度序列的邊際分布；跨座標共變異不直接進入，只能透過動態回饋（θ 改變 → 其他座標的梯度改變）間接改變這些邊際分布，並透過 Jacobian 進入 $Y$。L3b 使用實測的邊際尺度，所以回饋效應已含在輸入中；同一座標的時間相關不在此定理內，L3b 假設時間上為白雜訊。
- **【近似】** 第 $i$ 個座標若為純雜訊、梯度尺度 $\sigma_i$ 近似穩定，則 $u_i\approx\frac{\sigma_i}{\sigma_i+\epsilon}\times$（單位尺度的雜訊更新）。由此：
  $$\frac{d^2}{d_n^2}\approx\frac{\overline{E_i[\phi_i]}}{\phi_{MC}},\qquad \bar\kappa\approx\kappa_0\,E_i[\sqrt{\phi_i}],\qquad \phi_i=\Big(\tfrac{\sqrt{\hat v_i}}{\sqrt{\hat v_i}+\epsilon}\Big)^2$$
  - 上橫線表示 r50、r100、r150、r200 四個 checkpoint 的平均。
  - $\phi_{MC}=(1/1.01)^2=.980$ 是白雜訊 MC（梯度尺度 1e-6、eps 1e-8）本身已含的 eps 收縮。$\kappa_0=.1815/\sqrt{\phi_{MC}}=.183$ 是去掉這個收縮後的白雜訊 consistency。
  - $\kappa_0\sqrt{E_i[\phi_i]}$ 只是點預測的 Jensen 上包絡，不是實測的上界。
  - 這個式子沒有擬合常數；但 $\hat v$ 與 $d$ 來自同一個 run，所以這是 run 內的機制一致性檢查（純雜訊＋平穩尺度），不是樣本外預測。
- **【實證】$\sqrt{\hat v}$ 的分布（r200）。**

| run | $\sqrt{\hat v}$ 中位數 | $\sqrt{\hat v}<\epsilon$ | $\sqrt{\hat v}<10\epsilon$ | $\lvert u\rvert<.01$ | eps 收縮（r50→r200） | 多數座標 $<10\epsilon$ 的 LoRA 張量數（/384，A、B 分開計） |
|---|---|---|---|---|---|---|
| 1.5 DDPO（5 seed＋R04） | 1.2–1.4e-7 | 1.9–2.6% | 40–43% | 3.2–4.3% | .68–.71 → .79–.80 | 151–160 |
| V1D s42／s43／s44（s44 到 r200） | 0.6–1.0e-7 | 19–22% | 50–58% | 9.4–11.9% | .48–.52 → .62–.67 | 193–234 |
| NFT c1e-4（4 run） | 1.1–5.0e-6 | 0 | 0.1–4.3% | 0.9–2.4% | .90–.93 → .96–.99 | 0–11 |
| NFT 強 reference（Q4 strong 4 run＋modern s42） | 0.5–1.3e-6 | 0–0.1% | 4.6–19% | 3.0–8.2% | .83–.93 → .90–.96 | 12–63 |

- **【實證】非活動座標偏向 cross-attention。** 1.5 DDPO s42：cross-attention 各投影的 A／B 矩陣多數座標 $<10\epsilon$（最高為 v／k 的 A 矩陣 95–96%，兩者合計約佔全部非活動座標的 32%），self-attention q／k 的 A 約 41–43%，self o／v 只有 0–4%。V1D 的分布類似，但 self-attention q／k 的 A 矩陣也有 79–80%。
- **【近似＋實證】L3b 的結果（依方法選 run，不依結果；兩組分開報告）。**
  - 1.5 DDPO 的 5 個 seed＋1 個 replicate：未校正預測 .751–.762，實測 .743–.762。白雜訊 MC 的 $c_n$ 本身含 eps 收縮 $(1/1.01)^2=.980$（MC 梯度尺度 1e-6），校正後預測 .766–.777，6 個全部偏高 0.6–3.9%（殘差比 .962–.994）。另有兩個同量級、方向相反的近似誤差（r50–r200 四點平均漏掉 φ 最低的前 49 步；$\hat v$ 落後）。所以吻合程度是「幾 %」，留給 KL 或其他額外收縮的空間約 ≤ 4%。平均 |ln 誤差|：白雜訊地板 .281 → 未校正 .010 → 校正後 .021。（**Phase 3 撤回**：L3b 漏掉梯度尺度上升造成的 $\hat v$ 落後放大，約 ×1.3；經校準重播後實測 $d^2$ 仍短約 25%。見 P3-2a）
  - V1D 被低估：校正後 .60 對 .72、.59 對 .85；s44 到 r150 為 .56 對 .59（殘差比 1.07–1.45）。平均 |ln 誤差| .336 → .208。
  - 純雜訊下 $\bar\kappa$ 的點預測為 $\kappa_0E_i[\sqrt{\phi_i}]$（probe 直接算 $E_i[\sqrt{\phi_i}]$；$\kappa_0\sqrt{E_i[\phi_i]}$ 只是它的 Jensen 上包絡，不是實測的上界）：V1D .137／.140（實測 .127／.143；用未校正的 .181 為 .135／.139），1.5 DDPO .162–.163（實測 .165–.222，超出部分與正的 $s^2$ 相符，但 s46 的 $s^2\le0$ 仍高 2%）。未解釋：NFT modern s42 的 $\bar\kappa$ .135（預測 .179，非活動座標只有 5.8%），以及 V1D 活動座標的 $\bar\kappa$ .16 < .183；所以 eps 不能解釋所有低於白雜訊的 $\bar\kappa$。
- **【實證＋假說】V1D 為何被低估。** V1D 的梯度範數中位數由前 50 輪到後 50 輪上升 2.8 倍（s42）與 7.0 倍（s43）；1.5 DDPO 1.0–1.8 倍（中位 1.3；`train_log_stats.json`）。由 $\hat v$（全歷史平均）算出的收縮會高估後期 eps 的作用；而且 $\hat v$ 落後於當前尺度時，$|u|$ 會大於穩態值。兩者都會讓實測高於預測。偏差大小的排序（s43 > s42）與成長倍數的排序一致，但只有 2 個 run，屬【假說】。
- **意義。**
  - 1.5 DDPO 那 24% 的收縮有了事後提出、無擬合、在 5 個 seed＋1 個 replicate 上吻合到幾 % 的非 KL 機制（**Phase 3 撤回**：L3b 漏掉梯度尺度上升造成的 $\hat v$ 落後放大，約 ×1.3；經校準重播後實測 $d^2$ 仍短約 25%。見 P3-2a）。M1-D 的另一個錯誤輸入是「所有座標都以 $\eta$ 移動」：實際上 40–43% 的座標被 eps 壓住。
  - 這不排除 KL：校正後預測全部偏高 0.6–3.9%，留給 KL 或其他額外收縮的空間約 ≤ 4%（**Phase 3 撤回**：L3b 漏掉梯度尺度上升造成的 $\hat v$ 落後放大，約 ×1.3；經校準重播後實測 $d^2$ 仍短約 25%。見 P3-2a）。XM（β/44）是直接檢驗；數字預測與判定門檻已在任何 XM 結果存在前另行 commit（XM_EPS_PREREG.md）。
  - 對 $Y$ 沒有新的預測力；那需要 Jacobian（未建立）。

### Q1-5. timestep：差距不是一個數

- **【實證】NFT/DDPO 的同 seed 比值隨 timestep 而變（$j$ = 4／17／31／43，即 $t$ = .92／.66／.38／.14）：**
  - s42：92.3／4.9／1.38／0.47
  - s43：80.1／3.5／0.85／0.35
  - s44：15.3／1.4／0.54／0.22
- **【實證】兩法的漂移集中在不同 timestep。**
  - NFT 三個 seed 的 $Y$ 都有 84–88% 集中在 $t=.92$（高噪音）。
  - DDPO 的 35–58% 在 $t=.14$（低噪音），且在 $t\le.38$ 時 DDPO 的漂移**大於** NFT。
- 「4–10 倍」只是四個 grid 點不加權平均的結果。換成 KL 權重 $\kappa_j$（$\kappa_{43}/\kappa_4=71$）平均，結論會反轉。
- 【假說】低通 hack 是粗尺度的頻譜傾斜，主要由高噪音步決定。這與 NFT 在 $t=.92$ 的 velocity 改變為 DDPO 的 15–92 倍一致。DDPO 的 score 權重 $\propto b_k/\sigma_k^2$ 則集中在低噪音步。這是機制候選，**不是因果證據**。

### Q2. 假說記分表（現有證據；待決 run 留空格）

| 假說 | 現有證據 | 目前判定 | XM DDPO | XM NFT | REG | V1D（v1 DDPO） |
|---|---|---|---|---|---|---|
| KL 拉力（M1-D 等向版本，$k=26.9$） | 等向 $k$ 預測漫步收縮 .149，實測 .743–.762（較弱的等向拉力未被排除；eps 的事後一致性檢查與 .75 吻合到幾 %，Q1-A3；Phase 3：此吻合是抵消，見 P3-2a）；NFT c=1 的雜訊部分是否縮短無法分離 | **與資料不符**（只針對 $k=26.9$） | 待決 | — | 待決（mse／wmse 的 per-timestep $Y$） | — |
| eps 主導座標（審查 M4 後**事後**提出，不在 Q2-pre，不計分） | L3b：無擬合一致性檢查，1.5 DDPO 的 $d^2/d_n^2$ 校正後預測 .766–.777（實測 .743–.762，全部偏高 0.6–3.9%）；V1D 的 $\sqrt{\hat v}<10\epsilon$ 比例 50–58%（1.5 DDPO 40–43%，NFT ≤ 4%）；V1D 的 $d^2/d_n^2$ 低估（.58 對 .72／.85） | 與 1.5 DDPO 吻合到幾 %；V1D 不符（**Phase 3 撤回**：L3b 漏掉梯度尺度上升造成的 $\hat v$ 落後放大，約 ×1.3；經校準重播後實測 $d^2$ 仍短約 25%。見 P3-2a） | 數字預測見 XM_EPS_PREREG.md（主要：殘差比 ∈ [.93, 1.02]） | — | 待決 | 事後，不計分 |
| KL 拉力（只作用於敏感子空間） | 與上兩項一致；未直接檢驗（Phase 3：β 依賴集中在 v／o，配對對比 5/5；但額外收縮遍及所有 16 組，「因此不影響總距離」不成立；輸出敏感度未量。見 P3-2b） | 假說 | 待決（若 $Y>.01$ 則支持） | — | 待決 | — |
| 每步 SNR | DDPO 的 $\bar\kappa$ 在白雜訊值；NFT 弱 reference 明顯高於；分不出 ρ = .017 與 0 | 一致，不具決定性 | 待決 | 待決 | — | 部分：s42/s43 的 $\bar\kappa$ = .127/.143（比白雜訊更低）；Q2-pre 的「v1 相干訊號較多」預測（$\bar\kappa>.25$、$d^2/d_n^2>.9$）2/2 未命中 → 不支持 |
| Adam 預條件（雜訊地板） | DDPO $d^2/d_n^2$ = .75（5 seed）；（SGD 尺度模型在構造上不適用）；L4 依次要規則暫時保留 | **部分支持**（參數距離；依 V1D 計分降一級：$\bar\kappa$ 2/2 未命中）；對 $Y$ 的預測力與 L2b 相同 | 待決（預測 $d\in[19.5,21.9]$） | 待決 | 待決 | 部分：$d$ 命中 2/2，seg-cos 命中 2/2，$\bar\kappa$ 未命中 2/2 |
| timestep 加權 | 差距在 timestep 間差 0.2–92 倍 | **支持（作為量測因素）**；動態角色未檢驗 | — | — | 待決（mse arm） | — |
| off-policy | DDPO ρ ≡ 1；NFT 落後時程各 seed 相同 | 無證據（無法識別） | — | — | — | — |
| 非等向（輸出敏感度） | $a_c/a_n=57.6$（擬合值）；DDPO 的模組分布接近均勻 | 假說；建議以隨機方向擾動直接檢驗（Q3） | — | — | — | — |
| 非線性 | L4 之後 $p=0.06$ | 不需要 | — | — | — | — |

- **V1D 部分計分（非乾淨預註冊）。** 時間順序只部分可驗證：git 只證明 6f97c34（18:20:11 +0800 = 10:20:11 UTC）早於 42fe42d、且預測未改。實驗室唯讀 `stat`（2026-12-22 補）：
  - V1D r200 checkpoint 建立於 08:58:51（s42）與 09:46:15 UTC（s43），都早於 commit；s44 的 r200 在 10:28:43，晚於 commit。
  - Q2-pre 所引數字來自 10:05–10:07 UTC 那次 `drift_geometry` 執行；它的 log 沒有任何 V1D 列，因為當時的 glob 還不含 `P2_V1D_*`。
  - 第一個含 V1D 的輸出寫於 10:20:07 UTC（叢集時鐘）。同晚量得叢集與筆電的時鐘差在 [−0.8, +8.8] 秒內（叢集 NTP 已同步），所以這個輸出比 commit 早 3.2–12.8 秒（在整個時鐘差範圍內都早於 commit）。在此之前，叢集上沒有任何 V1D 預測量（$d$、$\bar\kappa$、$d^2/d_n^2$）的計算紀錄。
  - 共用檔案系統以 noatime 掛載，讀取時間無法證明。commit 時間由作者機器產生，也不是獨立證據。
  - 結論：叢集紀錄與「預測先寫」一致：Q2-pre 引用的數字來自不含 V1D 的 10:05–10:07 執行，且找不到更早計算 V1D 預測量的紀錄；但 V1D s42／s43 的 r200 checkpoint 在 commit 前 81／34 分鐘已存在，含 V1D 的輸出比 commit 早 3–13 秒，讀取時間（noatime）與 commit 時間都不是獨立證據。V1D 一格標為「非乾淨預註冊（叢集紀錄與預測先寫一致，未獨立驗證）」。之後的 XM／REG 預測 commit 要在結果存在前推到遠端，取得伺服器時間戳。XM、REG 不受影響（當時目錄不存在）。
  - $N_{v1}$ 實測為 7,864,320，與預估相同。
  - Q2-pre 寫的 $c_n(200)=1.027$ 來自較早的 MC；計分用 1.035，$d_n$ 由 24.11 變 24.21，不改變任何命中／未命中。
  - s42：$d=20.53$（命中 [18.7, 23.5]），$d^2/d_n^2=.719$；$\bar\kappa=.127$（**未命中** [.16, .23]）；seg-cos .05–.10（命中）。
  - s43：$d=22.37$（命中），$d^2/d_n^2=.854$；$\bar\kappa=.143$（**未命中**）；seg-cos .03–.05（命中）。
  - 「與 v1 NFT 位移 cosine」一格未計分（V1D 與 v1 NFT 的 checkpoint 不在同一個 θ0 群組，`drift_geometry` 沒有算），待補。
  - s44 的 $d$ 只到 r150，待決。（probe 在 r200 量到 s44 的 $\bar\kappa=.176$，落在 [.16, .23] 內；$d$ 待 `drift_geometry` 重跑後一起計分，不改變「2 個 run 未命中」。）
  - 依計分規則，「雜訊地板」欄的 $\bar\kappa$ 預測有 2 個 run 未命中，降一級。偏離方向是比白雜訊還低，不是朝相干訊號（> .25）。現有 MC 的所有雜訊變體（t3 .175、lognormal .184、timestep 混合 .178）都到不了 .127–.143，所以重尾**不能**解釋這個偏離。checkpoint 的 |u| 中位數／平均為 .53–.65（1.5 DDPO .79，高斯 .845），顯示大量近零更新。審查建議的替代假說（一部分座標幾乎不更新）已用既有 state.pt 檢驗（Q1-A3）：V1D 有 50–58% 的座標 $\sqrt{\hat v}<10\epsilon$（1.5 DDPO 40–43%，NFT ≤ 4%）。由 eps 收縮推得的 $\bar\kappa$ 點預測 .137／.140，與實測 .127／.143 相差 −7%／+2%；同一機制也與 1.5 DDPO 的 24% 收縮一致（事後）（Phase 3 修正：此一致是抵消，見 P3-2a）。但 V1D 的 $d^2/d_n^2$ 被低估（校正後預測 .60／.59，實測 .72／.85），而且 NFT modern s42 的低 $\bar\kappa$ 不能用 eps 解釋。v1 的梯度範數在訓練中上升 2.8–7.0 倍，$\hat v$ 落後當前尺度，是【假說】級的候選解釋。
- **XM、REG。** 2026-12-22T11:31:43Z 唯讀檢查時 run 目錄還不存在，**PENDING**。XM DDPO 的 eps／KL 數字預測已另行 commit（XM_EPS_PREREG.md）。`drift_geometry.py` 的 glob（`P2_XM_*`、`P2X_REG_*`、`P2_V1D_*`）會自動納入；B3 bank 的 $Y$ 需要另跑 B3。

### Q3. Pilot 的預註冊次要終點與停止規則（預算不變：確定 3.6 + 條件式 8.4 GPU-h，排在 wave 27/28 之後）

適用於 Pilot A（E1 Lagrangian 頻譜約束）、B（FOA）、C（data-reg）。主要終點不變：centroid/HF 斜率相對同 seed、同時進行的 λ ≡ 0 對照改善 ≥ 30%。全部在 D100 上評估，不碰 test100。

| 類別 | 終點 | 判定（相對同 seed 對照） |
|---|---|---|
| 獨立品質（NONINF） | FAD（VGGish，D100 reference） | 上升 ≤ +1.0 |
| | KL-PaSST | 上升 ≤ +0.05 |
| | Audiobox CU、PC（不在 reward 內的軸） | 下降 ≤ 0.10 |
| | CLAP 文字－音訊 | 只報告，不當 gate（M3 共用 CLAP encoder，不獨立） |
| | 真人盲聽 | 之後補，不當 gate |
| hack 轉移檢查（任一超出即標記） | 整合響度 LUFS（BS.1770） | \|Δ\| ≤ 1.0 LU |
| | crest factor（峰值/RMS，dB） | \|Δ\| ≤ 1.0 dB |
| | HF 能量比（> 4 kHz）、85% rolloff | 不得比對照更低 |
| | 時間包絡：最後 5 s RMS / 全段 RMS（淡出） | 相對差 ≤ 10% |
| | MuQ 多樣性（同 prompt 內平均成對 cosine 距離） | 下降 ≤ 10% |

- 判定方法：NONINF 以 D100 上的 prompt-cluster bootstrap（B = 2000）單側 95% 上界 ≤ 邊界為準；「不得比對照更低」改為「單側 95% 下界不低於對照的 −5%」；轉移檢查同樣以區間判定，點估計只報告。

- **停止規則（單 seed pilot，每項 ≤ 0.6 GPU-h）：** 符合以下任一條件就停止並報告為負面結果：
  - (i) 主要終點未達 30% 改善；
  - (ii) 任一獨立品質終點未通過 NONINF；
  - (iii) ≥ 2 項 hack 轉移檢查被標記。
  
  三項都通過才擴到多 seed。這樣可以避免把「頻譜改善」誤讀成「品質改善」，或把 hack 推到響度、動態、淡出、多樣性等方向。
- **由 Q1 新增的候選（只提出，不部署）：隨機方向擾動檢驗。**
  - 只做前向，不訓練：5 個隨機方向＋1 個 NFT 方向，各一次 bank 前向，約 0.5 GPU-h，可放進條件式預算。
  - 做法：把 $\theta_0$ 加上隨機擾動；逐模組範數與 A/B 比例都對齊 DDPO s42（DDPO 的模組 PR 為 137–157/192），每座標擾動標準差 ∝ $\sqrt{\phi_i}$（取自 probe 的 r50–r200 平均），再整體縮放到 DDPO 的逐模組範數（Q1-A3），測 bank $Y$。
  - 預測與判讀（數字門檻先定）：用 ≥ 5 個隨機方向的 bank $Y$ 平均，計算 $Y_{rand}/Y_{DDPO}$。
    - 落在 [0.8, 1.25]：與 L4（DDPO = 等向雜訊）一致。
    - \> 1.5：DDPO 位移避開敏感方向。原因可能是 KL 子空間拉力，**也可能**是梯度雜訊本身的非等向，需要 XM 區分：子空間假說預測 XM DDPO 的 $Y$ 會升向 $Y_{rand}$。
    - < 0.67：DDPO 雜訊集中在敏感方向，不支持子空間拉力為主。
  - 另做一組：沿 NFT 位移方向、縮放到 $d_c$ 的擾動，直接量 $a_c$。
  - 這一項本身不能單獨分開兩個 KL 假說；它提供 XM 判讀所需的「等向基準敏感度」。

### Phase 2 重現

```
python expr4/math_analysis/real/drift_geometry.py --root <EXPR4_ROOT> --out <OUT>   # 實驗室 CPU，2 核、≤ 3 GiB、nice 19，唯讀，約 80 秒
python expr4/math_analysis/real/adam_state_probe.py --root <EXPR4_ROOT> --out <OUT2>   # 實驗室 CPU，同上限，約 130 秒
python expr4/math_analysis/real/extract_b3.py --b3 <B3 JSON 目錄> --dg <OUT>/drift_geometry.json --out expr4/math_analysis/real/data
python expr4/math_analysis/q1_gap_uncertainty.py   # 約 35 秒
python expr4/math_analysis/q1_ladder.py            # 約 20 秒
```
`run_all.py` 已加入 `q1_gap_uncertainty` 與 `q1_ladder`（只讀已 commit 的 `real/data/`；`adam_state_probe.json` 直接複製自實驗室輸出；它需要實驗室的 state.pt，無法在本機重新產生，約 130 秒、≤ 3 GiB）。pytest 需要同一 commit 的 `temporal_nft/`（Phase 1 的 NFT loss 測試會 import）。

## Phase 3：epsilon 機制

（2026-12-22 第三階段。所有實證數字都來自實驗室 CPU 上唯讀讀取的既有 checkpoint（AdamW 的 `exp_avg`、`exp_avg_sq`、`step` 與 LoRA 張量）與 `training_log.csv`，沒有新訓練，沒有用 GPU。XM、REG 的 checkpoint 一律不讀（程式內有 assert）。test100 沒有用到；只用 D100 與訓練記錄。程式：`real/eps_probe.py`、`real/adam_sim_measured.py`、`real/gradscale_log.py`、`real/slim_p3.py`、`p3_eps_mechanism.py`、`xm_score.py`；資料 `real/data/eps_probe_slim.json`、`adam_sim_measured.json`、`gradscale_log.json`；結果 `results/p3_eps_mechanism.json`。）

（2026-12-22 UTC（台灣時間 12/23）依獨立審查（ADOPT WITH FIXES：3 高、8 中、13 低）修正本節：撤回已傳到 §0 與 Phase 2；U4 加入公平的常數基準；審查後新增的量全部標【事後】。）

涵蓋 26 個 run（皆為既有、已完成者）：

| 族 | run | 用途 |
|---|---|---|
| 1.5 DDPO β .04 | s42 formal、s43、s44、s45、s46（＋同 seed replicate R04） | 主體 |
| 1.5 DDPO β .02 | `P2_DDPO_kl02`（s42）、`kl02_s43`、`kl02_s44`、`b02_s45`、`b02_s46` | 同 seed 配對，量 β 效應 |
| 1.5 DDPO 不同 lr | 3e-4、1e-4、4e-5（s42，β .04） | lr 外推、雙線性檢驗 |
| 1.5 NFT | c 1e-4：formal、R03、s43、s44；強 reference：Q4 high strong s43、s44 | 對照 |
| v1 | DDPO s42–s44；NFT formal s42–s44 | 跨 backbone |

### P3-0. XM 計分器（優先項，先 commit）

- `expr4/math_analysis/xm_score.py`，**獨立的第一個 commit 784f2e9**。它照 2fab3da 中 `XM_EPS_PREREG.md` 的原文計分，門檻全部寫死。
- `tests/test_xm_score.py` 檢查兩件事：
  - 工作樹中的預註冊檔與 2fab3da 的 blob f2aee87 逐位元相同；
  - 每個常數與門檻都等於檔案中的數字（以 regex 從原文抽出比對）。
- 規則照原文：
  - 每個 seed 依 §3 表格分類；≥ 2/3 seed 同類才判定；只有 2 個 seed 時需 2/2；否則 PENDING（待決）。
  - (b)–(e) 只標記，不改判定。
  - 預註冊表沒有涵蓋「ρ ≥ 1.20 但 $d\notin[19.5,21.9]$」這一格。程式把它標為 UNCLASSIFIED，不判讀。
  - optimizer（eps、lr、step、betas）、N 或 `kl_beta` 與預註冊不符的 seed 會被排除並列出。
  - 只計 `STATUS.json` 為 PASS 的 item。
- **XM 目錄不存在的唯讀檢查。** 2026-12-22T14:59:21Z（叢集時鐘）：`ext/P2_XM_*` 0 個、`ext/P2X_REG_*` 0 個；佇列中沒有名稱含 XM 或 REG 的 job。
  - 之後的檢查：16:05:41Z（本軌道，XM／REG 目錄 0 個）；16:56:25Z（協調者，推送前：XM／REG 目錄 0 個、XM／REG job 0 個）。
  - 1e1c3c9（含 P3-2d 的 XM 探索性預報）commit 於 16:26:22Z，由協調者於 16:56:34Z 推送到 origin；這是預報的伺服器端時間戳。
  - 本修正 commit 前的檢查：2026-12-22T17:15:08Z（叢集時鐘，本軌道）：XM 目錄 0 個、REG 目錄 0 個、名稱含 XM 或 REG 的 job 0 個。P3-2d 的 XM 預註冊標籤判讀附註是在這之後、任何 XM 結果存在之前寫下的。
- **量測路徑自我檢查（`--formal-check`，15:25Z）。** 同一支程式量 formal DDPO s42／s43／s44，得 ρ = .9863／.9696／.9768；預註冊值為 .987／.970／.977，差 ≤ .0007。
- 一處文字差異（不影響判定）：預註冊寫 $\hat\kappa=.181\,E_i[\sqrt{\phi_i}]$，.181 是未校正的 MC consistency；`q1_ladder.py` 用 $\kappa_0=.1833$。計分器照原文用 .181，並在輸出中註明。(e) 只報告，不影響判定。

### P3-1. 離線 eps 敏感度（一步反事實）

**定義。** 對每個 checkpoint 重算 $u(\epsilon')=\hat m/(\sqrt{\hat v}+\epsilon')$，$\epsilon'\in\{0,10^{-10},10^{-9},10^{-8}(\text{實際}),10^{-7},10^{-6}\}$。
- $\hat m$、$\hat v$ 依存下的 step 做 bias correction，與 torch AdamW 相同。
- $\epsilon'=0$ 時令 $\sqrt{\hat v}=0$ 的座標 $u=0$。實測這類座標為 0 個。

**能預測與不能預測的。**
- 能預測：在動量固定時，下一步更新的大小與方向。
- 也能做走路長度的估計（【近似】）：假設梯度序列不變，用 L3b 的 $\sqrt{\Phi(\epsilon')/\Phi(\epsilon)}$，或用 P3-2 的模擬重播。
- 不能預測：
  - 回饋。eps 改變 → A 動得不同 → B 的梯度 $\propto A$ 改變；B 動得不同 → A 的梯度 $\propto B$ 改變（P3-3）。
  - policy 改變後 reward／advantage 分布的變化。
  - 輸出音樂的變化。
- 所以這是機制上的敏感度，不等於「用另一個 eps 重訓會得到的結果」。

**結果（r200；1.5 DDPO β .04 為 5 seed 的範圍；除標【近似】、【模擬】的兩列外都是【實證】）。** 以下比例都是相對實際 $\epsilon'=10^{-8}$。

| | ε′ = 0 | 1e-10 | 1e-9 | 1e-7 | 1e-6 |
|---|---|---|---|---|---|
| 1.5 DDPO：$\lVert u\rVert$ 比 | 1.13–1.15 | 1.12–1.14 | 1.11–1.13 | .63–.66 | .22–.26 |
| 1.5 DDPO：cos(u, u_actual) | .988–.990 | .988–.991 | .991–.993 | .950–.954 | .75–.77 |
| 1.5 DDPO：$\sqrt{\hat v}<\epsilon'$ 的比例 | 0 | ≤ .0003% | ≤ .0032% | 40.5–42.8% | 93–94% |
| 1.5 DDPO：走路長度比（L3b 重加權；【近似】） | 1.15 | 1.14–1.15 | 1.12–1.13 | .65–.66 | .26–.27 |
| 1.5 DDPO：走路長度比（P3-2 分段模擬重播，5 seed；【模擬】） | 1.16–1.17 | 1.16–1.17 | 1.14 | .63–.64 | .24–.25 |
| 1.5 NFT c1e-4：$\lVert u\rVert$ 比 | 1.006–1.017 | — | 1.005–1.015 | .91–.96 | .64–.80 |
| v1 DDPO：$\lVert u\rVert$ 比 | 1.25–1.27 | 1.23–1.25 | 1.18–1.19 | .67–.68 | .30–.33 |
| v1 DDPO：cos | .934–.944 | .947–.953 | .970–.973 | .93 | .72–.74 |
| 1.5 DDPO lr 4e-5–3e-4：$\lVert u\rVert$ 比 | 1.23–1.65 | — | 1.19–1.42 | .51–.57 | .16–.19 |

- **eps 在實際值附近是個溫和但遍及 40% 座標的收縮，不是凍結。**
  - $\sqrt{\hat v}<10\epsilon$ 的座標（1.5 DDPO 40.5–42.8%）承擔了實現漂移 $\lVert\theta_{200}-\theta_0\rVert^2$ 的 32.5–34.3%。
  - 真正被壓住的 $\sqrt{\hat v}<\epsilon$ 座標（1.9–2.6%）只承擔 0.4–0.5%。
  - 去掉 eps（ε′ → 0），更新長度只增加 13–15%，方向幾乎不變（cos .99）。
  - 加大到 1e-6 則 94% 的座標進入 eps 主導，更新縮到 1/4。
- **【實證】分組（5 seed 平均）。** ε′ = 0 時的 $\lVert u\rVert$ 比：
  - A/cross/v 1.68、A/cross/k 1.33、A/cross/o 1.21；
  - B/self/o、B/self/v 1.01；
  - 逐層的 A 為 1.09–1.25，最淺的 L0 與最深三層（L21–23）影響最小（1.09–1.11）。
- NFT 對 eps 幾乎不敏感（≤ 1.7%）。v1 DDPO 比 1.5 DDPO 更敏感（ε′ = 0 時 1.25–1.27 倍，cos .93–.94）。

### P3-2. 統一模型：eps、梯度尺度非平穩、KL／restoring pull、SNR 與 drift

**模型（每座標 $i$；【近似】）。**
$$E[\Delta\theta_i^2]\approx\eta^2\,\mathcal W_i\big(\{\sigma_{i,k}^2\},\epsilon\big)\;F(x_i)\;+\;\text{(相干項)},\qquad F(x)=\frac{1-e^{-2x}}{2x},\quad x_i=\frac{\eta\,h\,T}{\sqrt{\hat v_i}+\epsilon}$$
- $\mathcal W_i$ 是 AdamW 在零均值高斯梯度下 200 步的漫步長度，取決於：
  - 該座標分段（0–50、50–100、100–150、150–200）的梯度功率 $\sigma_{i,k}^2$；
  - 真實的 β1、β2、eps、lr、wd。
- **【實證】** $\sigma_{i,k}^2$ 由 r50／r100／r150／r200 的 $\hat v_i$ 解 EMA 的下三角方程式得到，負值截為 0。截斷比例構造上恆為 0（浮點誤差除外）：實際的 $v$ 給出非負的分段和，$v_{200}-\beta_2^{50}v_{150}=(1-\beta_2)\sum_s\beta_2^{200-s}g_s^2\ge0$；v1 的 1–4e-6 是浮點誤差。
  - 這一項同時包含 eps（座標尺度相對 eps）與梯度尺度的非平穩：$\hat v$ 落後於上升中的梯度時，$|u|$ 偏大。
  - 以 20% 的座標子樣本逐座標模擬（`adam_sim_measured.py`）。
- $F(x)$ 是 OU 型 restoring pull 對雜訊漫步的收縮。拉力率經 Adam 正規化：$\lambda=\eta h/(\sqrt{\hat v}+\epsilon)$。
- **擬合項只有 $h=h_0+h_1\beta$ 的兩個常數**，只用 s42 的 β .04／.02 配對擬合（恰好識別）。【事後】$F$ 的 OU 形式與全域 $\sqrt{\hat v}$ 是在看過所有 U3 殘差之後選定的（P3-2d）。$\sqrt{\hat v}$ 取各 run r200 所有 LoRA 張量中位數的中位數（實測）。
- **timestep 加權**只經由每輪梯度功率的組成進入 $\mathcal W$。Phase 2 L4h 的 timestep 混合 MC 顯示 $c_n$ 只變 ≤ 6%，所以在參數層級是小項；它對輸出層級的影響很大（Q1-5），但不在本模型內。
- **相干項（訊號）。**
  - 1.5 DDPO 無法識別。P3-2c 顯示，DDPO 的動量超額一致性 $s^2$ 由非平穩落後即可產生。
  - NFT 的相干項很大，不在本模型內。

**模擬器本身的偏差校準（【模擬】，`p3_replay_calibration.py`，n = 100,000 座標，固定 seed；結果 `results/p3_replay_calibration.json`）。**
- 涵蓋三種分段功率軌跡（平穩；×1.3 成長；A 型線性成長，即功率 ∝ ‖B‖² 從 0 線性長大）與兩種座標尺度（1e-6 無 eps 影響；1e-7 ≈ 1.5 DDPO 的 $\sqrt{\hat v}$ 中位數，eps 影響區）。
- C4、C5 為審查後新增（【事後】）：C4 是段內連續的功率軌跡（平穩、功率 ∝ t、功率 ∝ √t），同時檢查 L3b 本身；C5 是逐座標間歇（每個座標只在比例 q 的輪有梯度，乘 $1/\sqrt q$ 使變異數為 1，功率平穩），重播仍用由實現的 $\hat v$ 解出的分段功率與高斯梯度，和 U3 對真實資料的做法相同。

| 檢查 | 做法 | 結果 |
|---|---|---|
| C1 分段解＋重播，高斯梯度 | 用已知分段功率產生 r50–r200 的 $\hat v$，解回分段（`solve_segments`）再重播 | U3／真值 .998–1.003，截斷比例 0 |
| C2 同上，Student-t(3) 梯度（單位變異數，重尾） | 同上 | U3／真值 .970–1.009 |
| C3 逐輪梯度尺度起伏 | 以 5 個 1.5 DDPO β .04 run 實際的逐輪 grad_norm（逐輪 CV .73–.80）調制共同尺度，對照同序列的分段常數功率 | $d^2$ 比 .97–1.05 |
| （U2 的偏差） | 只用 r200 的 $\hat v$ 做平穩重播 | A 型成長時 .68–.73，×1.3 成長時約 .91 |
| C4a L3b 本身 | 平穩白雜訊；功率從 0 線性成長（∝ t） | L3b／真值：平穩 1.002／1.005（尺度 1e-6／1e-7）；線性成長 .64／.67 |
| C4b 段內連續成長 | 功率 ∝ t、∝ √t（U3 假設段內常數） | U3／真值 .95–.98（U3 偏低：A 的真實殘差若有偏，只會更大，偏差是保守的） |
| C5 逐座標間歇 | q = 1（對照）、.2、.05；純雜訊，無拉力 | 真值／U3：q = 1 1.003–1.005；q = .2 .93；q = .05 .79–.81。$\bar\kappa$ 真值／重播：q = .2 .97，q = .05 .87 |

- 結論：分段重播（U3）在 C1–C3 的情形下偏差都在幾 % 以內，所以 U3 的 25–27% 殘差不是解分段、重尾 $\hat v$ 雜訊或共同的逐輪起伏造成的假象。L3b 在平穩白雜訊下無偏（C4a），所以 U3/U1 ≈ 1.33 量的是非平穩。段內連續成長讓 U3 略為低估（C4b），方向是保守的。
- 逐座標間歇（座標只在少數輪有梯度）在已知真值模擬中會讓真值／U3 降到 .93（20% 輪有梯度）與 .79–.81（5%），不需拉力（C5）。它對 cross-attention k／v 的 A 欄是合理的，因為那裡的輸入是每輪單一 prompt 的 text state。
  - 約束只來自 $\bar\kappa$：5% 間歇使 $\bar\kappa$ 真值／重播降到 .87（以高斯真值為準則是 .181 → .136）。1.5 DDPO 實測 $\bar\kappa$／重播 5 seed 平均 1.02（逐 seed .93、1.04、1.04、1.18、.90），平均而言不支持強間歇，但個別 seed（s42、s46）落在 q = .2 與 .05 之間。V1D s42／s43 為 .77／.72，低於 q = .05 的水準，不排除。
  - 所以「額外收縮是拉力」與「逐座標間歇」目前無法區分；$\bar\kappa$ 只部分約束後者。
- 仍未檢查的情形：座標之間相關、梯度在時間上的自相關。

**階梯（ρ = 實測／預測；表內為各族的平均 |ln ρ|；U0–U3 都沒有擬合常數）。**

| 階 | 內容 | 1.5 DDPO β .04（5） | β .02（5） | lr 族（3） | v1 DDPO（3） | NFT c1e-4（4） | NFT 強（2） |
|---|---|---|---|---|---|---|---|
| U0 白雜訊地板 | $d_n^2=c_n\eta^2TN$ | .283 | .207 | .568 | .288 | 1.61 | .158 |
| U1 = L3b | $\overline{E_i[\phi_i]}/.980$（4 個 checkpoint 平均） | **.023** | .044 | .060 | .245 | 1.64 | .199 |
| U2 平穩重播 | 逐座標尺度＝r200 的 $\hat v$ | .070 | **.018** | **.008** | **.144** | 1.61 | .190 |
| U3 分段重播 | 逐座標分段功率（eps＋非平穩） | .298 | .257 | .125 | .239 | **.97** | **.026** |
| U3 × F（U4，2 個擬合常數；【事後】） | ＋Adam 正規化 restoring pull | 擬合 s42；其餘 seed 見下 | | | | — | — |

- U2 在 β .02、lr 族與 v1 上的 |ln ρ| 最小（粗體），這也是抵消：U2 省略落後的放大（使預測偏短），又用最後、最大的 $\hat v$，所以 φ 最大、eps 收縮最小（使預測偏長）。

**【實證】ρ 的各 run 值。**
- 1.5 DDPO β .04：U1 .962–.994；U2 .918–.945；U3 .734–.748。
- β .02：U1 1.016–1.086；U2 .969–1.027；U3 .757–.790。
- lr 3e-4／1e-4／4e-5：U1 1.053／1.074／1.060；U3 .806／.901／.945。
- v1 DDPO：U1 1.19–1.45；U3 .74–.82。
- NFT c1e-4：U3 1.87–3.01。
- NFT 強：U3 .956／.993。

**P3-2a.【實證＋近似】Phase 2「eps 解釋那 24%」需要修正：L3b 的幾 % 吻合是兩個方向相反的效應互相抵消。**
- 經校準的純雜訊重播（U3）已經把 eps 與量到的梯度尺度非平穩都算進去。真實 DDPO 的 $d^2$ 仍比 U3 短 25–27%（β .04，5 seed：ρ_U3 .734–.748；在 $d$ 上是短 13–14%；反過來說，重播的 $d^2$ 比實測長 34–36%）。
- L3b 的 4 點平均 φ 沒有包含非平穩落後效應。U3 與 L3b 的差距 ρ_U1/ρ_U3 為 1.30–1.34（5 seed），也就是非平穩落後使 $d^2$ 增加約 30–34%，而這部分正好抵消了 restoring 收縮。
  - 【假說，部分支持】非平穩在 LoRA-A 較大：A 的梯度 ∝ ‖B‖（P3-3 定理），B 從 0 長大，所以 A 的梯度功率一路上升、$\hat v_A$ 一路落後。
  - 校準中「A 型線性成長」的功率軌跡讓平穩重播低估到 .68–.73，與 U2/U3 的差距方向一致。
  - 【實證，事後】A／B 分解（5 seed）：U3/U2 為 A 1.29–1.31、B 1.19–1.24；ρ_U3 為 A .65–.68、B .83–.84。所以非平穩兩者都有、A 較大，而額外收縮集中在 A（A 約佔實測 $d^2$ 的 48–50%）。
  - Phase 2 Q1 寫「梯度尺度只略升，所以那 24% 不是 $\hat v$ 落後造成的」。這句話仍然成立，因為落後讓漫步變長、不是變短；但它漏掉了落後的放大效應。
- 因此 1.5 DDPO 的 $d^2/d_n^2=.756$（s42）應分解為三個因子：

| 因子 | 對 $d^2$ 的作用 | 來源 | 性質 |
|---|---|---|---|
| eps | 約 ×.77（Φ/.980，5 seed .766–.778；重播估計 $1/1.16$–$1.17^2$ = .73–.74） | Φ/.980 | 量測 |
| 梯度尺度非平穩 | 約 ×1.30–1.34 | U3/U1 | 量測輸入＋模擬 |
| restoring 收縮 | 約 ×.73–.75 | U3 殘差（ρ_U3） | 殘差，非獨立量測 |

  三者按定義相乘恆等於 R（.756），這是記帳，不是檢查。實質證據是：(i) U3 經已知真值校準（C1–C3）；(ii) L3b 在平穩白雜訊下無偏（L3b／真值 1.002／1.005（座標尺度 1e-6／1e-7），校準 C4），所以 U3/U1 來自非平穩；功率從 0 線性成長時 L3b／真值為 .64／.67。
- Phase 2 寫「留給 KL 或其他額外收縮的空間約 ≤ 4%」（Q1-A3），應撤回，改為：
  - eps 是一個真實、量得到的收縮：$d^2$ 約 ×.73–.78（重播／L3b）；ε′ → 0 的走路長度比 1.15–1.17。
  - 還有一個約 25%（$d^2$）的額外收縮。
  - 兩者都有，但後者被非平穩效應遮住。
- 「額外收縮」不一定是拉力。長時間尺度上負自相關的梯度也會縮短漫步，在 $d$ 上兩者無法區分。
  - 第二個非拉力的候選是逐座標間歇（座標只在少數輪有梯度）：它是純雜訊，但高斯重播會高估它的漫步（校準 C5）。
  - 短時間尺度（約 10 步的動量窗）的實測 $\bar\kappa$ 平均不低於重播（5 seed 平均 .185 對 .181；但 s42、s46 低 7–10%，P3-2c），所以平均而言不是短時間的反向修正。
  - U4 把它寫成拉力，是一個模型選擇。

**P3-2b.【實證】β 效應存在；β 依賴的部分集中在 v／o 投影（v／o 分組分析為【事後】；輸出敏感度未量）。**
- **同 seed 配對（同 θ0、同取樣雜訊；權重空間 cos .35–.64）的 ρ 比值（β .02／β .04）。** 5 個 seed 全部 > 1：
  - U1：1.04–1.11；
  - U3：1.02–1.07。
- **【近似】β 項的保留檢驗（擬合 s42，測 s43–s46）。** 模型 $\rho\propto e^{-k\beta}$ 對 U1 的配對比值：
  - 預測誤差 |ln| .025；
  - 不含 β 項時為 .069。
  - 改善 .044，通過 Phase 2 的保留規則（≥ .02）。
  - 對 U3 的改善為 .037 → .022（.015），未達 .02。
- 【事後】以 P3-2 認為較正確的 U3 為基準，保留規則未通過（改善 .015 < .02）；主要證據是符號（U3 比值 1.02–1.07，5/5，單側符號檢定 p = .031）。U1 的比值在兩個 β 臂的非平穩不同時會被放大（例：s45 的梯度範數成長 β .02 為 2.00、β .04 為 1.28，U1 比值 1.106，U3 比值 1.032）。
- 【近似，事後】若拉力 ∝ β（OU 形式、$h_0=0$），β 減半應使 ρ_U3 ×1.15–1.16（5 seed）；實測 1.02–1.07，所以額外收縮的大部分不與 β 成正比（OU 形式下 β 份額 22%，log 線性下 37%）。
- **【實證】分組（U3 的逐組實測／預測，β .02 對 β .04 的配對比值，5 seed）。**
  - A/self/o、A/self/v、A/cross/o、A/cross/v：1.10–1.12，5/5 seed > 1；
  - B/self/o、B/self/v：1.05–1.06，5/5；B/cross/o 1.04，5/5；B/cross/v 1.01，3/5；
  - q／k 各組：.99–1.05。只有 B/self/k（1.02）是 5/5，其餘 1–4/5。
  - v／o 的 A 組本身也走得比純雜訊重播短得多（β .04，ρ_U3 的 5 seed 平均）：A/self/o .50、A/cross/o .55、A/self/v .57、A/cross/v .60。
  - q／k：A/cross/k .67、A/cross/q .71、A/self/q .81、A/self/k .86；B 的 q／k 組 .86–.92。
  - 【事後】收縮最多的 4 組正好是 β 效應最大的 4 組。這一部分是機械性的：β .04 的 ρ_U3 同時出現在兩個量中。
  - 【實證，事後】配對對比：每個 seed 的 ln 比值（A v／o）− ln 比值（A q／k）為 +.04 至 +.14，5/5 > 0；全部 v／o 對全部 q／k 為 +.02 至 +.10，5/5。
- **判讀。**
  - 【假說】KL 測的是 transition 的 velocity 差，對直接改變輸出的 v／o 路徑敏感；q／k 只透過注意力分布間接影響輸出。
  - β 依賴的部分集中在 v／o（相關）。但額外收縮本身遍及所有 16 組（ρ_U3 .50–.92），v／o 組承擔約 44% 的 $d^2$，總收縮約 25%。所以 Phase 2「拉力只在小子空間，因此不影響總距離」的後半句不成立。
  - v／o 是否為輸出敏感子空間未量（需 P3-4 的 JVP）。

**P3-2c.【實證＋模擬】DDPO 的動量超額一致性可由非平穩性產生；DDPO 沒有可偵測的相干訊號。**
- U3 純雜訊重播在 r200 給出 $\bar\kappa$ .175–.188、$s^2$ .015–.025（1.5 DDPO β .04）。實測為 $\bar\kappa$ .165–.222、$s^2$ .008–.057（R04 .067）。
- 落後效應：最近的梯度比 $\hat v$ 的歷史平均大，$\hat m^2/\hat v$ 就大於白雜訊值 $b=(1-\beta_1)/(1+\beta_1)$。
- Phase 2 讀作「超出部分與正的 $s^2$ 相符」的現象，平均而言不需要訊號；但個別 seed 的實測散布（s45 .057）大於重播。
- 逐 seed 的 $\bar\kappa$ 實測／重播為 .93、1.04、1.04、1.18、.90（s42–s46）。
- NFT 則不同。s42 的實測 $\bar\kappa$ .665（重播 .327）、$s^2$ .66（重播 .12），是真正的相干訊號。但 NFT s43 的 $\bar\kappa$ .279 與重播 .279 相同，表示該 seed 的「高一致性」全由非平穩造成；它的漂移超額（ρ_U3 3.0）是長時間尺度的相干漂移，不在 10 步的動量窗內。

**P3-2d.【近似，事後】U4（Adam 正規化 restoring pull，2 個擬合常數）的樣本外檢驗。**
- **擬合值（只用 s42 的 β .04 與 .02）。** $h_0=2.71\times10^{-7}$、$h_1=1.90\times10^{-6}$。β .04 時拉力中 β 的份額為 22%。
- **測試：U3 的 ρ，預測／實測的平均 |ln 誤差|。**

| 測試集 | U4（加 pull） | 常數基準：s42 同 β 的 ρ_U3（2 常數） | 單一常數：s42 β .04 | 不加 pull（ρ_U3 = 1） | 判讀 |
|---|---|---|---|---|---|
| 1.5 DDPO 其他 seed（s43–s46，β .04 與 .02，8 個 run） | .018 | **.014** | .023 | .279 | 跨 seed：與常數基準無差別（只表示 ρ_U3 跨 seed 可重現） |
| lr 族（s42 的 lr 3e-4、1e-4、4e-5；15 倍 lr 範圍外推） | **.024** | .173 | .173 | .125 | lr：U4 有鑑別力 |
| v1 DDPO（跨 backbone） | .227 | **.060** | .060 | .239 | v1：比常數差約 4 倍（反證 U4 形式） |

- 「不加 pull」一欄預測 ρ_U3 = 1，已被 U3 殘差排除，是稻草人基準；公平的基準是同樣用 s42 常數的「常數基準」（審查 H2）。

- **重要限制：** $h_0$（若 h 對 β 線性，則與 β 無關、佔 78% 的拉力）**來源未識別**。
  - $h_0$ 本身來自兩個 β 點的線性外推，只在 h 對 β 線性時存在；h(β) 若為凹函數，$h_0$ 可以是 0。XM 直接檢驗。
  - 組別層級：共同 h 的 Adam 正規化拉力預測 √v̂ 最小的組收縮最多（A/cross/v 的組中位 √v̂ 約 1.1e-8，應比 A/self/o 的約 3.5e-7 收縮快約 17 倍）；實測 A/self/o .50、A/cross/v .60，組別 ρ_U3 與組中位 √v̂ 的 Spearman 為 +.03（s42，16 組；5 seed 平均 +.09）。U4 是全域描述性擬合，機制未獲支持。【事後】（模型形式在看過所有 U3 殘差後選定）
  - 候選：policy-gradient 目標在權重空間的曲率；LoRA 雙線性造成的梯度與參數相關；reward 正規化的自洽效應。
  - 都未檢驗，屬【假說】。
  - 本模型只是一個在 lr 外推上優於常數的全域描述；它不說明額外收縮是什麼，也不支持「Adam 正規化」這個機制。
- **【近似，非預註冊】XM 的探索性預報（寫於任何 XM 結果存在之前：1e1c3c9 commit 於 16:26:22Z，16:56:34Z 推送到 origin，推送前 16:56:25Z 的唯讀檢查 XM／REG 目錄與 job 皆 0 個；不改 XM_EPS_PREREG.md 的任何門檻，也不參與其判定）。**
  - U4 預報：預註冊量 ρ_XM ≈ 1.05／1.03／1.03（s42／s43／s44），落在預註冊的「(1.02, 1.10] 部分支持」格。
    - 算法：ρ_U1(formal) × F(x_XM)/F(x_formal)。
    - 假設：XM 的 Φ 與非平穩因子和 formal 相同。這個假設不成立時預報失效。
    - 這個測試是 β 方向的外推（擬合只用了 β .02、.04）。
  - 若改用 U1 上的 $e^{-k\beta}$ 外推，為 1.08–1.12（k 取 s42 擬合值 1.08–1.10，取 5 seed 平均 1.10–1.12）；線性外推為 1.10–1.11。
  - 所以模型形式造成的範圍是 [1.03, 1.12]，跨過 1.10 的分界。
  - 若 XM 落在 [.93, 1.02]，表示 β 項在 β → 0 端飽和得比 U4 更快；若 ≥ 1.20，表示 U4 錯誤。
- **XM 預註冊標籤的判讀附註（審查 M4；寫於任何 XM 結果之前，不改任何門檻或規則）。** XM 計分時照 2fab3da 原文報告判定，不改。但 ρ 以 L3b 為分母，而 L3b 在 β .04 的吻合是抵消（P3-2a），所以各標籤的意義要這樣讀：
  - [.93, 1.02]「H_eps 支持」：只表示「以 L3b 單位計，β 依賴的額外收縮 ≤ 約 3%」，不表示 eps 是唯一來源，也不表示沒有與 β 無關的額外收縮（相對 U3 的約 25%）。注意 β .02 的 s43／s44 已得 ρ_U1 1.016／1.018（在 [.93, 1.02] 內），s42 為 1.043。
  - (1.02, 1.10]「部分支持」：以 L3b 單位計，β 依賴的收縮約 2–10%，與 β .02 配對的 U1 比值（1.04–1.11）同量級。
  - (1.10, 1.20)「不足以判定」與 ≥ 1.20 且 $d\in[19.5,21.9]$「H_KL」：β 依賴的收縮大於 β .02 配對所示；「KL」在此只指 β 依賴的部分。
  - 所有情形下，與 β 無關的那部分額外收縮都不在標籤的回答範圍內；XM 的 ρ_U3（需以 `adam_sim_measured.py` 唯讀讀 XM 的 r50–r200 state.pt）會另外以【事後、探索性】報告，不參與判定。

### P3-3. 為什麼 eps 主導的座標集中在 cross-attention v／k 的 LoRA-A

**【定理】（LoRA 的梯度結構；條件：$y=W_0x+sBAx$，梯度只經由 $BA$ 進入）。**
- $\partial L/\partial A=s\,B^\top\sum_n\delta_nx_n^\top$，$\partial L/\partial B=s\sum_n\delta_n(Ax_n)^\top$，其中 $\delta_n=\partial L/\partial y_n$。
- 推論 (i)：$B_0=0$（本研究所有 run 都是，`B0_all_zero` = true）時，第 1 步 A 的梯度恰為 0，所以 $u_A=0/(0+\epsilon)=0$。除 decoupled weight decay（$-\eta\lambda A$，第 1 步起即作用）外，A 只在 B 離開 0 之後才開始動。
- 推論 (ii)：若 $\delta$ 與 $x$ 獨立、$E[\delta\delta^\top]\propto I$、$E[xx^\top]\propto I$，則每座標平均梯度功率比為
  $$\overline{v_A}/\overline{v_B}=\lVert B\rVert_F^2/\lVert A\rVert_F^2 .$$
  一般情形還要乘上對齊因子 $\kappa_\delta/\kappa_x$：B 的欄對齊 $\delta$ 的高變異方向程度，除以 A 的列對齊 $x$ 的高能量方向程度。
- 推論 (iii)：同一 $x$ 下，$E[(\partial L/\partial A)_{rj}^2]$ 近似可分解為「列因子 × 欄因子」，欄因子來自輸入通道 $j$ 的能量。B 則可分解為「輸出通道因子 × rank 因子」。

**【實證】檢驗（r200；$\hat v$ 的時間平均用 β2 權重對 $\lVert B_t\rVert^2$ 在 checkpoint 間做線性內插）。**

1. **雙線性比值。** $\log_{10}$（實測 $\overline{v_A}/\overline{v_B}$ ÷ 等向預測 $\langle\lVert B\rVert^2\rangle/\lVert A\rVert^2$）的模組中位數：
   - 1.5 DDPO β .04（5 seed）在 r200 為 .05–.11，即實測為預測的 1.1–1.3 倍；r50 時為 .42–.48。
   - v1 DDPO 在 r200 為 .04–.06，r50 為 .53–.60。
   - NFT c1e-4 在 r200 為 .72–.98（5–10 倍），v1 NFT .44–.66。
   - lr 較小的 DDPO（B 較小）在 r200 仍高：lr 3e-4 .46，1e-4 .77，4e-5 .83。
   - 判讀：DDPO 在 B 長大後接近等向預測；B 還小時（早期、小 lr）與 NFT 遠高於預測，表示 B 對齊 $\delta$ 的系統成分（【假說】，未檢驗）。
2. **lr 縮放（s42，β .04，lr 4e-5／1e-4／3e-4／6e-4）。**
   - $\overline{v_A}\propto\eta^{1.87}$，$\lVert B\rVert^2\propto\eta^{2.06}$，$\overline{v_B}\propto\eta^{0.35}$。
   - A 的 $\sqrt{\hat v}<10\epsilon$ 比例依序為 99%／94%／73%／53%。
   - 定性符合（A 的梯度隨 ‖B‖ 增大）：lr 越小，A 越被 eps 壓住。定量上，推論 (ii) 的等向預測斜率為 0.35 + 2.06 − 0.08（‖A‖² 的斜率）= 2.32，實測 1.87；小 lr 時雙線性 obs/pred 比值差 3–7 倍（第 1 點：lr 族 log10 .46–.83）。
   - 單一 seed；這個方向是我在看資料前於工作筆記中推得的，但沒有事先 commit，視為事後。
3. **哪些模組的 A 被 eps 壓住。**
   - 以 $\tfrac12\log_{10}(\overline{v_B}\langle\lVert B\rVert^2\rangle/\lVert A\rVert^2)$ 作為 A 的預測梯度水準，對 A 的 $\sqrt{\hat v}<10\epsilon$ 比例做模組間 Spearman：1.5 DDPO −.90 至 −.91（5 seed），v1 DDPO −.91 至 −.93，NFT c1e-4 −.42 至 −.66。
   - 結論：A 被壓住的程度由「該模組的梯度水準（$\overline{v_B}/\lVert A\rVert^2$）× $\lVert B\rVert/\lVert A\rVert$」決定。
   - cross-attention k／v 的 B 本身也被壓住（5 seed 平均：B/cross/k 62%、B/cross/v 72% 的座標 $<10\epsilon$），表示經由 text 條件路徑回傳的梯度最小。再乘上雙線性的 $\lVert B\rVert/\lVert A\rVert<1$，A 就落到 eps 以下：A/cross/k 93%、A/cross/v 96%。
   - self o／v 的梯度最大：B 0–.04%、A 2–4%。
4. **同一矩陣中「哪些座標」被壓住：由輸入通道決定。**
   - 對 $\log_{10}\sqrt{\hat v}$ 做二因子分解：A 的欄（輸入通道）解釋 59–97% 的變異，列（rank）只解釋 2–37%；B 的列（輸出通道）解釋 59–91%（1.5 DDPO）。NFT、v1 類似。
   - A 的欄剖面，即輸入通道上 $\log_{10}\sqrt{\hat v}$ 的平均（1.5 DDPO β .04，5 seed 平均）：
     - 同輸入的模組相關高：cross k vs cross v .75（輸入同為 encoder states）；cross k 跨層 .68；self q vs self k .80；self k vs self v .47。
     - 不同輸入的模組相關約 0：cross k vs 同層 self q −.006，是負對照。
     - 跨 run 可重現：DDPO 不同 seed .93；DDPO vs NFT .48；NFT 不同 seed .72。
   - v1：self q vs k .97，cross k vs self q −.009。
   - 結論：被 eps 壓住的座標由欄（輸入通道）決定，與 seed 無關；與「text encoder states 中能量低的通道」假說一致（通道能量未直接量）。二因子分解的純雜訊基準：欄 ≈ 1/r = 12.5%、列 ≈ 0。
   - 「同輸入 → 同欄剖面」只部分成立：self k 與 self v 同輸入，相關只有 .47（self q vs k 為 .80）。
5. **對權重與輸出的影響。**
   - 【實證】權重空間（r200）：把 $\sqrt{\hat v}<10\epsilon$ 的座標重設回 θ0，$\lVert\Delta W\rVert^2$ 保留 63–67%（1.5 DDPO，5 seed）。cross k／v 只保留 22–33%，即重設 eps 主導座標會讓 cross k／v 的權重變化失去 67–78%。重設活動座標只保留 18–19%（兩者不相加為 1，因為 $\Delta W$ 含 A、B 的交叉項）。
   - $\Delta W=BA_0+B\Delta A$ 中，$BA_0$ 佔 57–60%：DDPO 的權重變化大半是 B 的隨機漫步經過固定的隨機初始 A0。
   - NFT 重設後保留 99–100%。
   - 這些座標對**輸出音樂**的影響需要經過 Jacobian（P3-4），沒有量到。

**判讀：假說是否成立。**
- brief 的假說（「B 從 0 開始，A 的梯度 ∝ ‖B‖，DDPO 下 ‖B‖ 很小，所以 A 被壓住」）**部分成立，需要修正**：
  - 「A 的梯度 ∝ ‖B‖」成立（定理）；lr 縮放定性符合（實測斜率 1.87，等向預測 2.32）。
  - 但 DDPO 的 ‖B‖ 並不比 NFT 小（12.4–12.7 對 3.2–4.5，Phase 2）。DDPO 的 A 被壓住，是因為 DDPO 回傳到 LoRA 的梯度小得多（r200 每座標 $\overline{v_B}$ 小 135–7,960 倍，rms 約 12–89 倍；Phase 2 的梯度 rms 為 9–73 倍）。
  - 「集中在 cross k／v」來自兩點：該路徑的梯度水準最低（B 也被壓住）；以及輸入通道決定哪些欄落到 eps 以下（與 text states 通道能量不均的假說一致；通道能量未直接量）。
- 「cross-attn k／v 只看到固定的 text-encoder states」與欄剖面的結果一致（同輸入高相關、異輸入 0 相關）。但 text state 本身的通道能量沒有直接量（需要 text encoder 前向，不在 CPU 上限內）。

### P3-4. 參數漂移 → 輸出漂移（Jacobian／JVP／有限差分）

- **CPU 可行性：不可行（記憶體）。**
  - 1.5 sft DiT 的權重檔為 4,787,825,604 bytes（`ext/sft.py:55` 的註解）。base 檔的大小沒有另外量。
  - 本軌道上限為 3 GiB、2 核，權重檔本身就超過上限；所以沒有實測 CPU 前向時間。
  - 依新的資源規則，也不應為此在 GPU 節點上申請大記憶體的 CPU job。
- **低成本替代（已做）：權重空間歸因（P3-3 第 5 點）與跨 run 權重空間幾何（P3-5）。** 它們不經 Jacobian，只能當作輸出效應的上游指標。
- **GPU 成本估計（不部署）。**
  - 計時基準：既有 B3 cell（多個 checkpoint × 64 個 bank 值＋載模型）實測牆鐘 5–7 分鐘；W29_PROBE 的估計為 15 分鐘（5 個隨機方向＋DDPO＋NFT）。
  - 有限差分 JVP 設計：沿 {DDPO s42 位移、其 eps 主導子集、活動子集、NFT s42 位移、NFT 只 v／o、NFT 只 q／k} × 2 個步長（線性檢查），約 12 次 bank 前向，約 0.3–0.4 GPU-h。
  - 沿 NFT 方向分解成音訊特徵（響度、crest、HF、fade）需要完整取樣＋VAE 解碼：20 prompt × 2 clip × 4 個 α，約 0.3 GPU-h。
  - 合計約 0.6–0.8 GPU-h；若加上 P3-5 的各段增量方向（8 次 bank 前向），約 0.8–1.1 GPU-h。須先預註冊、經獨立審查，排在現有實驗之後。
- **W29_PROBE（隨機方向等向基準）**尚未產出（wave 29 lane 1 第 12 個，預計約 12/23 07:00Z）。不重複做，產出後用於 Q3 的判讀。

### P3-5. NFT 多維退化：參數端

**【實證】跨 seed 權重空間幾何**（r200，$\Delta W=BA-B_0A_0$，不同 seed 的 A0 不同，所以只能在權重空間比較）：

| 配對 | cos（總和） | v／o 投影平均 | q／k 投影平均 |
|---|---|---|---|
| 1.5 DDPO β .04 不同 seed（10 對） | ≤ .004 | .000 | .003 |
| 1.5 DDPO β .02 vs β .04 同 seed（5 對） | .35–.64 | .51 | .45 |
| 1.5 NFT c1e-4 不同 seed（5 對；formal 與 R03 同為 seed 42，獨立 seed 3 個、獨立配對 3 對） | .10–.32 | .22 | .11 |
| 1.5 NFT 強 reference 不同 seed（1 對） | .009 | .014 | .004 |
| 1.5 NFT c1e-4 vs 強 reference 不同 seed（6 對） | .02–.05 | .04 | .01 |
| v1 NFT 不同 seed（3 對） | .35–.43 | .42 | .11 |
| NFT vs DDPO（同 seed） | \|cos\| ≤ .004 | — | — |
| 同 seed replicate：NFT formal vs R03 | .90 | — | — |
| 同 seed replicate：DDPO formal vs R04 | .60 | — | — |

- NFT 學到一個**跨 seed 可重現的權重空間成分**，集中在 v／o 投影；q／k 的變化大多是 seed 特有的。
- DDPO 不同 seed 的權重空間 cos ≈ 0，但這個量在結構上被壓低：DDPO 的 ΔW 有 57–60% 是 $BA_0$，而 $A_0$ 依 seed 而異。與 $A_0$ 無關的 B 欄空間重疊，DDPO 只有 .017–.019（隨機基準 .006；1.5 NFT c1e-4 .05–.19）。ΔA 列空間重疊（v／o）DDPO 為 .10–.15（隨機基準 .004），接近 NFT 強 reference 的 .18–.19（NFT c1e-4 .19–.28）：輸入端的結構連 DDPO 也共享，與共享的欄剖面一致（P3-3 第 4 點）。
- 強 reference 的 NFT 不同 seed 之間幾乎正交（.009，只有 1 對）。強拉力壓掉了共享成分，剩下的位移以雜訊為主（與其 ρ_U3 ≈ 1 一致，P3-2）。
- 同 seed 的 DDPO β .02 與 β .04 cos .35–.64：漫步部分相同（共享變異 12–41%，與同設定跨卡 replicate 的 .60 相當）。配對設計的檢定力主要來自 $d$ 的跨 seed 變異很小（全距 1.3%）；兩個 β 臂即使不配對也不重疊（$d$：β .04 為 17.46–17.68，β .02 為 17.96–18.71）。
- KL 的 β 效應也集中在 v／o（P3-2b）。所以 v／o 同時承載 reward 的系統方向與 β 依賴（輸出敏感度未量；相關證據）。

**【實證，事後】D100 特徵的共變結構**（CPU 軌道的 `moves_elsewhere.csv`，只用 D100 的 1.5 Base arm；這裡只做結構分析，不重做 CPU 軌道的計數）：
- 96 個 NFT arm 的 14 維特徵位移（以各特徵的中位絕對值標準化，不置中）：
  - 第一主成分佔 80%，第二佔 17%。
  - PC1 同時載在變大聲（LUFS +.34、RMS +.27）、壓縮（crest −.27）、fade 消失（fade2 +.48、env slope +.38）、包絡變平（env SD −.46）與變暗（centroid、rolloff 約 −.11）上。
- 跨 arm 的相關：ΔLUFS 與 Δcentroid −.52（越暗越大聲），crest 與 centroid +.60。
- 響度／變暗比（每降 1 kHz centroid 增加的 LU）中位數 1.27，IQR [.68, 2.01]（n = 87）。所以退化大致是一個共同模式，但比例在 arm 間差約 3 倍，不是固定比例。
- DDPO 21 arm：PC1 佔 87%，載在包絡（env slope +.46、env SD −.44、fade2 +.40）與高頻（> 6 kHz −.33）上，LUFS +.02。
  - 跨 arm 的 ΔLUFS–Δcentroid 相關 −.59，與 NFT 同號。
  - 響度／變暗比中位數 −1.4，但 IQR [−3.6, 1.9] 跨 0（n = 9）。DDPO 的位移很小，比值不穩，方向無法判定。

**【實證，事後】逐 checkpoint 的方向動態**（`real/dir_dynamics.py`，實驗室 CPU job 2304，唯讀；資料 `real/data/dir_dynamics.json`，摘要在 `T6_direction_dynamics`）。
- 涵蓋 11 個 run：1.5 NFT c1e-4 ×4、強 reference ×2、v1 NFT ×3、1.5 DDPO ×2（雜訊對照）。全部 $B_0=0$（已檢查），所以 $\Delta W(r)=B_rA_r$。
- 「增量」指 $\Delta W(r)-\Delta W(r-50)$。

| 量 | r50 | r100 | r150 | r200 |
|---|---|---|---|---|
| 1.5 NFT c1e-4 不同 seed（5 對；獨立 3 對）：累積 cos | .002–.008 | .03–.04 | .08–.14 | .10–.32 |
| 同上：增量 cos | .002–.008 | .05–.06 | .09–.21 | .03–.39 |
| v1 NFT 不同 seed（3 對）：累積 cos | .01–.03 | .05–.13 | .17–.28 | .35–.43 |
| 同上：增量 cos | .01–.03 | .08–.18 | .19–.31 | .41–.46 |
| 強 reference 不同 seed（1 對）：累積 cos | .002 | .008 | .008 | .009 |
| DDPO 不同 seed（1 對）：累積 cos | .001 | .002 | .002 | .003 |
| B 欄空間重疊（輸出端，v／o）：1.5 NFT c1e-4 | .05–.07 | .08–.11 | .10–.15 | .11–.19 |
| 同上：v1 NFT | .10–.12 | .11–.13 | .13–.15 | .15–.16 |
| 同上：強 reference | .06 | .07 | .09 | .09 |
| 同上：DDPO（雜訊對照） | .017 | .018 | .019 | .019 |

- 子空間重疊的隨機基準為 r/d = .006（1.5）、.003（v1）。DDPO 的 .02 高於隨機基準，因為輸出端梯度本身非等向；所以以 DDPO 當雜訊對照，而不是用隨機基準。
- **權重空間的跨 seed 對齊是後期才出現的，但其中一部分是結構性的。**
  - 早期 $\Delta W\approx BA_0$，落在 seed 特有的隨機 $A_0$ 列空間中，所以 r50 的跨 seed cos 必然接近 0。
  - 與 $A_0$ 無關的輸出端量（B 的欄空間）顯示，NFT 在 r50 已經與其他 seed 共享子空間：v／o .05–.07，DDPO 只有 .017。這個共享到 r200 增為約 2 倍。
  - 所以兩個讀法都成立：共享的輸出方向很早就存在；權重空間的對齊要等 A 離開 $A_0$ 才看得見（雙線性）。
- **NFT 的權重變化後期加速，而且方向持續。**
  - 最後 50 輪佔 $\lVert\Delta W(200)\rVert^2$ 的比例：1.5 NFT c1e-4 為 .77／.74／.54／.40（formal／R03／s43／s44）；v1 NFT .58–.66；強 reference .20–.21；DDPO .35。
  - 相鄰增量的 cos：1.5 NFT c1e-4 .17–.49，v1 NFT .24–.56，DDPO .03–.08（接近隨機漫步），強 reference −.06–.18。
  - 強 reference 的 $\lVert\Delta W\rVert^2$ 幾乎飽和（.70 → 2.01，s43）。
- **同 seed 的 c1e-4 與強 reference 早期相同、後期分開。**
  - 累積 cos 在 r50 為 .97／.98，到 r200 降為 .44／.67（s43／s44）。
  - 最後一段增量的 cos 只有 .09／.24。
  - 強拉力主要壓掉的是後期那段持續的共享方向。
- 同 seed replicate（formal vs R03）的增量 cos 為 .96／.92／.81／.86。在 seed 與資料順序相同時，軌跡可重現。

**判讀（三個候選）。**
- **(a) Generator Jacobian 耦合**（同一個參數方向同時造成變暗與變大聲）：需要 P3-4 的 JVP，未檢驗。
  - 現有證據相容：NFT 的變化集中在跨 seed 共享的 v／o 成分；特徵位移 80% 落在一個模式上。
  - 但比例不固定，表示不只一個方向。
- **(b) 參數共享**（同一組模組同時承載兩種變化）：v／o 同時承載 reward 的系統方向與 β 依賴，是必要條件，但不足以證明。逐模組群的 ablation（只套用 NFT 的 v／o 或 q／k 部分）需要 GPU，已列入 P3-4 的設計。
- **(c) 最佳化動態**（先變暗、後變大聲）：本軌道沒有逐 checkpoint 的音訊特徵，屬 CPU 軌道的資料端。
  - Phase 2 的參數空間線索：NFT 的相鄰段 cos .26–.58，方向在轉。
  - 參數端的新證據（上表）：NFT 的權重變化在最後 50 輪加速、方向持續，強拉力把它壓掉。這是「系統梯度逐步累積」的動態特徵。
  - 若響度與壓縮主要來自後期那段增量，而變暗來自早期，(c) 就成立。這可以用 P3-4 的 JVP 沿「各段增量」方向直接檢驗：r50、r100、r150、r200 四個增量方向，每個方向 2 個步長。這只多 8 次 bank 前向，約 +0.2–0.3 GPU-h。
- 結論：**三者都不能被現有資料排除**。
  - 現有參數端證據支持「NFT 學到一個集中在 v／o、跨 seed 部分共享、後期加速累積的方向」。
  - 它是否同時造成變暗與變大聲，要靠 JVP 裁決。

### P3-6. 若 XM 無法區分機制：最小 ε × KL 控制實驗（草案，不部署）

- **觸發條件。** XM 預註冊判定為 PARTIAL、H_EPS_INSUFFICIENT、PENDING（無多數）或 UNCLASSIFIED，並且排在所有現有工作之後。
- **為什麼需要。** P3-2a 顯示 eps（約 ×.77）、非平穩（約 ×1.30–1.34）與額外收縮（約 ×.73–.75）在 β .04 下互相抵消。XM 只改 β，分不開「KL 拉力」與「β 改變後 ‖B‖、$\hat v$、Φ 連帶改變」。前提修正（審查 M5）：β 依賴所在的 v／o 組並非都不受 eps 影響（見下），所以這個設計檢驗的是「β 依賴與 eps 是否經由同一批座標」，而不是預設兩者分離。
- **設計（DDPO、1.5 Base、200 更新，其餘與 formal 相同）。** 2 × 2 因子，其中兩格已存在：

| | β = .04 | β = 9.03e-4 |
|---|---|---|
| ε = 1e-8 | formal（已有） | XM（已有） |
| ε = 1e-10 | **新 E1** | **新 E2** |

  - `train.optimizer.eps` 是 config 鍵（`train.py:183`）。
  - 最小版只跑 s42：2 個 run，約 1.6 GPU-h（以 DDPO 200 更新 `minutes_estimate` 48 分鐘、controller 預算 144 分鐘估）。
  - 建議版跑 s42＋s43：4 個 run，約 3.2 GPU-h。
- **預註冊預測（草案；數字在部署前由獨立審查確認）。**
  - **H_eps 部分。** 由 P3-1 的模擬重播，ε 1e-8 → 1e-10 使走路長度 ×1.168／1.164（s42／s43）。U4 的拉力率含 $1/(\sqrt{\hat v}+\epsilon)$，ε 變小會讓 $F$ 略降。合併預測 $d_{E1}/d_{formal}$ = 1.155／1.152（`eps_kl_control_draft`），容忍區間草案 [1.10, 1.20]。
  - **交互作用（主要檢定）。** β 依賴集中在 v／o，其中同時含非 eps 主導（A/self/o、A/self/v）與 eps 主導（A/cross/v 96%、A/cross/o 81%）的組。若 β 依賴的收縮與 eps 經由不同座標作用，則
    $$\Delta=\ln\frac{d^2_{E2}}{d^2_{E1}}-\ln\frac{d^2_{XM}}{d^2_{formal}}\in[-.03,\,.03].$$
    $|\Delta|>.06$ 表示 KL 與 eps 經由同一批座標交互作用。介於中間記為不確定。
    - U4 本身給 Δ = .0044／.0042（s42／s43）。
    - 雜訊尺度：同 seed replicate（formal vs R04）的 $\ln d^2$ 差為 2 ln(17.675/17.607) = .008，但只有 1 對。改用 5 seed 的 $\ln d^2$ 跨 seed SD（.011）：軌跡去相關時（同 seed 的 β 配對 cos 只有 .35–.64，正是這種情形）SD(Δ) ≈ 2 × .011 = .022，所以 .06 約為 2.7 SD。
    - 檢定力：XM 對 formal 的 β 主效應 ln $d^2$ 約 .06（U4）至 .11–.13（exp-k），所以 |Δ| > .06 只能偵測「β 效應在兩個 ε 下差一倍以上」；中等的交互作用偵測不到。
    - 可考慮的逐組終點：Δ 改用 A/cross v／o 對 A/self v／o 的 ln $d^2$ 差，那是 eps 主導與 β 敏感座標重疊的地方。但這個對比的跨 seed SD 為 .018（β .04，5 seed），SD(Δ) ≈ .036，雜訊更大；而且既有 β 配對在這個對比上的 β 效應為 −.01 至 +.06（5 seed，方向不一致）。所以 2 個 seed 不足以當主要終點；列為次要終點，或改跑 ≥ 3 seed。
  - 每個 seed 各自判定，2/2 一致才下結論。
- **成本與排程。** 先預註冊並經獨立審查；排在 wave 27／28／29 與所有現有 item 之後；不擴大其他矩陣。

### P3-7. 記分表（Phase 3 新增；事後項另行標記）

| 假說 | Phase 3 證據 | 判定 |
|---|---|---|
| eps 是 DDPO 漂移收縮的唯一來源（Phase 2 讀法） | 經校準的純雜訊重播已含 eps，實測 $d^2$ 仍短 25–27%；L3b 的吻合是非平穩（×1.30–1.34）與額外收縮（×.73–.75）抵消 | **不支持**（修正 Phase 2） |
| U3 的 25–27% 殘差是重播的假象 | 已知真值的校準：高斯 .998–1.003、t3 .970–1.009、共同逐輪起伏 .97–1.05、段內連續成長 .95–.98（U3 偏低，保守）；逐座標間歇 .93（20% 輪有梯度）、.79–.81（5%）（真值／U3） | 不支持（分段、重尾、共同起伏）；逐座標間歇未排除，受 $\bar\kappa$ 部分約束 |
| eps 造成可量的收縮 | 一步反事實 ‖u‖ 比 1.13–1.15（ε′ → 0）；走路長度比 1.15–1.17；40–43% 座標 | 支持（量測；反事實不含回饋） |
| KL（β）造成額外收縮 | β .02／.04 同 seed 比值 5/5 > 1（U1 1.04–1.11；U3 1.02–1.07，單側符號檢定 p = .031）；保留檢驗 U1 通過、U3 未通過；拉力 ∝ β 時應為 ×1.15–1.16 | U3 比值 5/5 > 1：支持（小；5 個配對）；額外收縮大部分不與 β 成正比（事後） |
| KL 拉力作用在輸出敏感子空間（v／o）【事後】 | β 效應在 v／o 的 A 組 1.10–1.12（5/5）、B self o／v 1.05–1.06（5/5）；q／k .99–1.05（僅 B/self/k 5/5）；配對對比 A v／o − A q／k +.04 至 +.14（5/5）；但額外收縮遍及所有 16 組 | β 依賴集中在 v／o：支持（相關；配對對比 5/5）；「輸出敏感」：未檢驗 |
| Adam 正規化的 restoring pull（含 β 無關項 $h_0$）【事後】 | 2 常數，s42 擬合；誤差：8 個其他 seed run .018（常數基準 .014）、lr 外推 .024（常數 .173）、v1 .227（常數 .060）；組別 Spearman +.03 | 部分：只在 lr 外推上優於常數；跨 seed 無鑑別力；v1 比常數差；組別排序與 1/√v̂ 不符；$h_0$ 為外推（事後） |
| A 的梯度 ∝ ‖B‖（雙線性） | 定理；lr 縮放 $\overline{v_A}\propto\eta^{1.87}$（等向預測 2.32，定性符合）；DDPO r200 等向比值 1.1–1.3 倍 | 支持（定性） |
| eps 主導位置由輸入通道決定（能量假說未直接檢驗） | A 的欄解釋 59–97%（純雜訊基準 12.5%）；同輸入 r = .47–.80、異輸入 r ≈ 0；跨 seed .93 | 支持（事後提出的檢驗） |
| DDPO 有相干訊號 | 動量 $s^2$ 由非平穩重播即可產生（平均） | 不支持（無法與 0 區分） |
| NFT 學到跨 seed 共享方向 | 權重空間 cos .10–.32（1.5，獨立 3 對）、.35–.43（v1），集中在 v／o | 支持 |
| NFT 的共享方向在後期加速累積，強拉力壓掉它【事後】 | 最後 50 輪佔 ‖ΔW‖² .40–.77（強 reference .20）；相鄰增量 cos .17–.56（DDPO .03–.08）；輸出端子空間重疊 r50 已高於 DDPO 對照，r200 約 2 倍 | 支持（參數端；與輸出的關係待 JVP） |
| NFT 響度／壓縮由 generator Jacobian 耦合造成 | 特徵 80% 在一個模式（PCA 為【事後】），但比例差約 3 倍；JVP 未做 | 待決（需 GPU） |

### P3-8. XM 的 NFT 組（只報告，不下因果結論；2026-12-23 新增）

- **做了什麼。** `P2_XM_nft_c4428em6_s42/43/44` 把 NFT 的 reference 係數從正式的 1e-4 提高到 4.428e-3（約 44 倍），其他設定相同。規則見 `PHASE2X_W26F_PREREG.md` §B、`PHASE2X_W26J_PREREG.md` 與 `XM_EPS_PREREG_AMENDMENT_1.md` A3.3／A4。W26F 對這一組只寫了方向預測：若正則強度是主因，這一組應該「明顯比正式 NFT 動得少」，沒有數字門檻。
- **資料與估計。** D100 開發集（100 個 prompt），沒有使用 test100。95% CI 來自 4000 次 prompt 重抽（FAD 1000 次），與報告管線相同；正式 NFT 三列與既有報告表逐位相同，表示估計方法一致。程式 `expr4/math_analysis/xm_nft_arm.py`，輸出 `xm_nft_arm.json`。
- **卡別。** XM 在 RTX 5070 Ti 訓練並生成，對照同卡 Base；正式 NFT 在 RTX 5090 訓練並生成，對照 5090 的 Base。

**表 A：各自減同卡 Base**

| run（卡） | ΔM3 | ΔCLAP | ΔKL-PaSST | ΔFAD | Δ重心 (Hz) | GQ |
|---|---|---|---|---|---|---|
| XM s42（5070 Ti） | −0.685 [−1.048, −0.325] | −0.151 [−0.180, −0.123] | +0.820 [+0.605, +1.050] | +10.30 [+8.02, +12.20] | −1144 [−1330, −971] | FAIL |
| XM s43（5070 Ti） | −1.019 [−1.455, −0.607] | −0.161 [−0.188, −0.132] | +0.898 [+0.680, +1.129] | +13.38 [+10.53, +15.94] | −983 [−1169, −815] | FAIL |
| XM s44（5070 Ti） | +0.988 [+0.807, +1.163] | −0.026 [−0.049, −0.002] | +0.180 [+0.029, +0.339] | +2.43 [+1.24, +3.52] | −688 [−823, −567] | FAIL |
| 正式 s42（5090） | −0.548 [−0.923, −0.184] | −0.151 [−0.182, −0.120] | +0.894 [+0.689, +1.111] | +11.31 [+8.62, +13.62] | −1133 [−1319, −958] | FAIL |
| 正式 s43（5090） | +1.170 [+0.948, +1.378] | −0.067 [−0.094, −0.040] | +0.360 [+0.171, +0.564] | +4.57 [+2.94, +5.90] | −876 [−1034, −735] | FAIL |
| 正式 s44（5090） | +1.094 [+0.924, +1.262] | −0.015 [−0.039, +0.007] | +0.177 [+0.014, +0.355] | +2.71 [+1.48, +3.89] | −648 [−783, −527] | FAIL |

**表 B：XM（5070 Ti）− 正式（5090）。上列為原始配對差，下列為各減同卡 Base 後的差（DiD）**

| seed | ΔM3 | ΔCLAP | ΔKL-PaSST | ΔFAD | Δ重心 (Hz) |
|---|---|---|---|---|---|
| s42 原始 | −0.135 [−0.375, +0.070] | −0.001 [−0.018, +0.014] | −0.065 [−0.185, +0.062] | −0.94 [−2.20, +0.32] | −14 [−34, +4] |
| s42 DiD | −0.136 [−0.376, +0.071] | −0.001 [−0.017, +0.015] | −0.074 [−0.187, +0.041] | −1.00 [−2.26, +0.22] | −12 [−32, +7] |
| s43 原始 | −2.188 [−2.624, −1.769] | −0.094 [−0.124, −0.067] | +0.546 [+0.367, +0.747] | +8.87 [+6.28, +11.78] | −109 [−180, −43] |
| s43 DiD | −2.190 [−2.626, −1.769] | −0.094 [−0.123, −0.066] | +0.538 [+0.359, +0.738] | +8.81 [+6.20, +11.79] | −107 [−178, −40] |
| s44 原始 | −0.105 [−0.189, −0.036] | −0.011 [−0.020, −0.002] | +0.012 [−0.040, +0.064] | −0.22 [−0.51, +0.13] | −43 [−53, −32] |
| s44 DiD | −0.106 [−0.191, −0.036] | −0.010 [−0.020, −0.001] | +0.004 [−0.050, +0.056] | −0.28 [−0.58, +0.08] | −40 [−52, −28] |
| 三 seed 平均（原始；為正的個數） | −0.809（0/3） | −0.035（0/3） | +0.164（2/3） | +2.57（1/3） | −55（0/3） |
| s42 敏感度：減 5070 Ti 訓練的正式 NFT（DiD） | −0.927 [−1.155, −0.708] | −0.037 [−0.058, −0.019] | +0.110 [−0.005, +0.237] | +3.60 [+2.14, +5.18] | +40 [+16, +65] |

- 讀表 B 必須同時引用的跨卡界限：
  - 訓練卡：NFT c = 1 三個 seed ≤ .015 M3、≤ .06 FAD；NFT c = 1e-4 s42 的各卡平均 .03 M3、.06 FAD。
  - 生成卡（DiD 已抵消）：≤ .10 FAD、≤ .008 M3、≤ .002 CLAP、≤ .012 KL-PaSST。
- **對卡別敏感（s42）**：FAD、KL-PaSST、重心在主要比較與敏感度比較中符號相反，這三項的 s42 差異不解讀。M3 與 CLAP 符號一致。
- **判讀。**
  - 三個 seed 的 GQ 全部 FAIL，重心下降 688–1144 Hz，與正式 NFT 的 648–1133 Hz 相近。「明顯動得少」的預測**不支持**。
  - XM − 正式的 M3 在三個 seed 都是負的，但 s42 的 CI 含 0；s44 的差（約 −0.11）小於正式 c = 1e-4、s42 四次重跑之間的離散（ΔM3 從 −0.548 到 +0.249），平均主要由 s43 決定。所以不宣稱「提高 reference 會降低 M3」。
  - s43 的結果型態改變：正式 NFT 是 M3 上升而品質下降，XM 是 M3 與品質同時崩壞。
  - 訓練紀錄中的 reference 偏差在前 150 輪很小（≤ .0042），s42 與 s43 在最後 50 輪升到 1.34 與 .63，s44 到第 200 輪仍是 .0066。在這個強度下，懲罰沒有阻止後期的快速漂移。
  - 這與報告的劑量掃描一致：c = 1e-3 與 1e-2 同樣沒有保住品質；品質損害明顯變小是在 c ≥ 0.3。
- **限制。** 每個 seed 只有一次訓練；訓練卡與係數同時改變（s42 有同卡型的敏感度比較，s43／s44 沒有）；只看 D100；不能推論到 0.004 以外的係數。

### Phase 3 重現

```
python expr4/math_analysis/xm_score.py --root <EXPR4_ROOT> --out <OUT> [--formal-check]   # XM PASS 後由實驗室 runner 呼叫
python expr4/math_analysis/real/eps_probe.py --root <EXPR4_ROOT> --out <OUT>            # 實驗室 CPU，2 核，≤ 3 GiB，nice 19，唯讀，約 80 秒（26 run）
python expr4/math_analysis/real/gradscale_log.py --root <EXPR4_ROOT> --out <OUT>        # 只讀 training_log.csv
python expr4/math_analysis/real/adam_sim_measured.py --root <EXPR4_ROOT> --out <OUT>    # 同上限，約 6.5 分鐘；mmap 讀 checkpoint；記憶體守門
python expr4/math_analysis/real/slim_p3.py --eps <OUT>/eps_probe.json --gs <OUT>/gradscale_log.json --sim <OUT>/adam_sim_measured.json --out expr4/math_analysis/real/data
python expr4/math_analysis/p3_eps_mechanism.py                                          # 本機，約 5 秒，只讀 real/data
python expr4/math_analysis/p3_replay_calibration.py                                     # 本機，約 320 秒（--quick 較快），只讀 gradscale_log.json；C4／C5 為審查後新增
python expr4/math_analysis/real/dir_dynamics.py --root <EXPR4_ROOT> --out <OUT>          # 實驗室 CPU，2 核，--mem 4G，唯讀（P3-5 的逐 checkpoint 方向）
python -m pytest expr4/math_analysis/tests/test_p3.py -q                                 # 11 項，約 10–40 秒；分析測試寫到暫存目錄，不覆蓋 results/
```
- 實驗室 job：
  - eps_probe 為 job 2291，在一台小記憶體節點上執行，結束於新資源規則之前。
  - 模擬為 job 2295，在大記憶體的主機節點上執行：2 核，`--mem` 3G；記憶體守門在節點 MemAvailable < 25% 或 RSS > 3 GiB 時停止。
  - dir_dynamics 為 job 2304，同一節點，`--mem` 4G（job 2303 是先前沒有子空間重疊量的版本，已被 2304 取代）。
- 後續的 CPU job 一律送大記憶體的主機節點，不送小記憶體的 GPU 節點。
- `eps_probe_slim.json` 等資料需要實驗室的 state.pt，無法在本機重新產生。
