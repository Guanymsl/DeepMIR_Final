# LIT_FINE_GRAINED_CREDIT:細粒度信用分配(temporal / spatial / token / timestep / section credit)文獻審查

- 審查日期:2026-12-14(台灣時間;搜尋自 2026-12-13 23:10 起進行,跨日完成)。
- 對照對象:同資料夾 `OUR_METHODS_BRIEF.md`(A3、A6、λ 排程、box projection、weighted double centering、pooled std、`local_only`、K1/K1-c/K2/M1/R1/P1、Phase IV 問題 1–6)。
- 先前紀錄 `..\..\TemporalDiffusionNFT\docs\LITERATURE_REVIEW.md` 只初步列了 OmniNFT 與 ReCAST、未逐式核對;本檔逐式核對並擴充。
- 讀取方式:arXiv HTML 全文在本機轉成純文字後,逐節閱讀 method 與 appendix;MORPH 由 Zenodo 附檔 PDF 轉文字閱讀;RLinf 直接讀 GitHub 原始碼(main commit `5f0fa979`,2026-12-12)。搜尋引擎的摘要只用來找論文,結論一律以原文為準。
- 關鍵:第 3A 節的代數恆等式顯示 A6 = (1−λ)·a_g + λ·(逐秒組內相對 advantage),是判讀第 1–3 節的前提。
- 結論用語:「未找到」一律指「在第 8 節列出的搜尋中未找到等價工作」,不代表沒有人做過。

---

## 1. 最接近我們的 5 篇(排名與一句話理由)

| 排名 | 論文 | 一句話理由 |
|---|---|---|
| 1 | **SpatialFlow-GRPO**(arXiv 2606.26872) | 式 (6) Â^mix = (1−α)Â^g + α·Â_{i,r}:整體 advantage 與「逐區域組內 z-score」的凸組合,並對 α 做排程(式 7)。依第 3A 節,這就是 A6 的同一族,差別只在逐區域 std 與空間軸。 |
| 2 | **When Fine-Grained Credit Assignment Helps and Hurts**(arXiv 2610.35497) | 式 (3.3) A_{i,t} = A_i^out + λ·(r_{i,t} − μ_t)/σ_t 與我們的 c = a + λℓ 同一個模板。它固定 λ 時觀察到 PRM reward hacking,把 λ 衰減到 0 後緩解,對應我們的 (d)(f)。 |
| 3 | **MORPH**(Zenodo 10.5281/zenodo.24751671,2026-12-02) | 在**音樂** flow matching 上做「flow time × musical section」的雙時間信用(2×2 factorial,交互項顯著),也比較了 std 正規化(lagged scale)。這直接觸及 Phase IV 問題 5 與 (e)。 |
| 4 | **RLinf 的 Diffusion-NFT 影片管線**(GitHub RLinf/RLinf,commit `89b0cd5f`,2026-08-19 起) | 開源程式中已有「逐 frame-chunk 的 group advantage → 逐位置 NFT optimality probability」。映射 `0.5 + A/(2·adv_clip)` 與我們完全相同,只是沒有雙向置中與 λ。 |
| 5 | **SCANNER / TextDART**(arXiv 2610.20794) | 式 (9) A_{i,k}(p) = ω_k·A^glob + (1−ω_k)·A^reg(p):混合權重隨 noise level 變、local 項隨空間位置變。這正是 c(i,k,τ) = a_i + λ(τ)ℓ_{i,k} 的形式(空間版)。 |

次接近,依序:

- LongCat-Video-Avatar 1.5(2605.26486):影片 diffusion GRPO 的逐時間分段 group advantage,約等於 A6 在 λ=1、std 不同時的版本。
- DATC(2610.32772):mean 保持且有上下界的 token 權重;寫出共享參數耦合 L_t L_uᵀ;在 LoRA 參數空間驗證增益。
- Token-Level Video RL(2610.01973):影片 frame / spatial credit,附 bias–variance 的粒度理論。
- ReCAST(2609.13425):建在 DiffusionNFT 上;reward × noise timestep 權重矩陣,有雙邊際約束。

---

## 2. 我們的哪些主張已被做過(或已有實質重疊)

| 我們的主張 | 已有工作 | 重疊程度 |
|---|---|---|
| 擴散 / flow RL 中逐「內容時間」(幀 / 段 / 秒)的 group-relative 信用 | LongCat-Video-Avatar 1.5 §3.3 式(1)(2)(逐時間分段、σ^max);RLinf `grpo_video`(`frame` / `video` 模式);TVRL frame-level credit;ViPO 時空 advantage map(式 8);DenseDPO 1 秒段落偏好;MORPH 音樂段落 | **已做過**(影片已多篇;音樂有 MORPH) |
| NFT 損失中 w 隨內容位置改變 | RLinf `rlinf/algorithms/diffusion/nft.py`:`_align_nft_signal` 把 [B, num_steps] 的 advantage 對齊到逐位置 energy,`_postprocess_advantages` 映成 (A+c)/(2c);設定 `nft_gather_type: action_level`;π-StepNFT 把逐環境步 GAE 映成 NFT 分數(式 63) | **已做過(程式層級)**,沒有論文化,也沒有雙向置中 |
| 整段 advantage + λ × 局部 advantage | When-FG 式 (3.3);Euphonium(process adv + outcome adv);SpatialFlow-GRPO 式 (6);SCANNER 式 (9) | **已做過**;依第 3A 節,A6 是此族的一個參數化 |
| λ 退火 | When-FG:λ = 0.5 到 update 20,之後 0.5[1−(u−20)/10]³ 衰減到 0(App. C.1);SpatialFlow-GRPO:α 用 cosine warmup **遞增**(式 7);SCANNER:隨 noise 調整 ω_k 並做消融 | **已做過(經驗層級)**,沒有理論 |
| 細粒度信用會加速 exploit 有偏 RM | When-FG §6.2(固定 λ → process reward 上升、outcome 下降,44.1% rollout 被截斷);PURE Thm 1(sum-form credit 的誤差隨 horizon 放大);S2T-RLHF(過度細化放大 reward 不確定性);SpatialFlow-GRPO(只用 region advantage 會放大局部雜訊);TVRL B.8(1×1 credit 隨 evaluator 不穩) | **經驗上已做過**;沒有「局部化 RM 偏差 → λ* 高估」的理論 |
| 保留整段 advantage 的有界配置 | DATC 式 (8)(9)(B9):Σw_t = T(mean 1),w ∈ [1/λ, λ],KL 最優 softmax,保留 sign 與 mean;ReCAST 式 (15)(19) 行列邊際的 Sinkhorn;CoCA 式 (15) Σ_t R̂ = r;S2T-RLHF 式 (10) 質量守恆;TVRL Σ_g w = 1;ABC Prop. 3.1 | **部分做過**。我們的「加權 capped-simplex 歐氏投影」本身是已知最佳化原語(Wang & Lu 2015,arXiv 1503.01002);用在 NFT optimality probability 上則未找到 |
| 用 running / pooled 尺度取代當批群組 std | MORPH Prop. 3 與 Table 2(lagged task scale:no-norm、current-branch std、LOO std 比較);Stepwise-Flow-GRPO App. C.1(joint vs per-step 正規化);RLinf `video` 模式(整組 [steps, G] 共用 std);LongCat σ^max | **補救手段部分已做過**;κ 膨脹的式子未找到 |
| 雙時間信用(內容時間 × 擴散 noise level) | MORPH(flow step k × section b,式 11–14,factorial 交互項 +.026);SCANNER(noise level k × 空間位置 p,式 9) | **已做過**(音樂一篇、影像一篇) |
| reward 空間的信用 ≠ 參數空間的更新 | DATC App. A.2 式 (A15)(A16):共享參數經 L_t L_uᵀ 耦合不同位置;App. C.5 在 LoRA 參數空間量測一階增益 P,與獨立 logit 預測 X 的 Spearman = .619;TVRL B.7 明說它的分析不涵蓋共享參數;OmniNFT §4.2 分析逐層梯度並做 gradient surgery | **問題已被意識到並部分量測**,沒有「投影與 KᵀK 是否交換」的分析 |
| 置換(placebo)對照 | CAST Table 2「shuffled correspondence」;TVRL Table 3「3×3 shuffled」 | 訓練結果層級的 placebo **已做過**;梯度空間的 placebo 對照未找到 |

---

## 3. 在本次搜尋中未找到等價工作的主張

以下各項皆限於第 8 節列出的查詢與來源。

1. **把 G×T reward 矩陣的 two-way ANOVA 交互項明確當作信用**:所有找到的工作都是單向置中(逐位置跨樣本置中,或列內標準化),再搭配逐位置 std。同時滿足「同一 RM、共用整段 std、交互項列和與行和皆為 0」的組合未找到。注意第 3A 節:數學上它是凸組合族的一員,所以這一點屬於「解讀與精確性質」層級的新穎,不是新的估計量族。
2. **K1**:E[ĝ_λ] = (1−λ)μ₀ + λD,D 只保留「逐秒 reward × 逐秒 log-likelihood 貢獻」的對角對;以及「λ 只有在耦合局部時才是純縮放,否則會旋轉方向」。未找到。最近的是 TVRL B.7(在固定預算下 u_f ∝ c_f 最優;N_eff 變異數)與 DATC 的獨立 logit 一階增益。另外,policy gradient 的 reward-to-go(丟掉非因果交叉項)與網路化多智能體 RL 的截斷局部 Q 理論可能是相近的既有理論,本次**未查核**,建議另派查證。
3. **K1-c**:兩個 reward 聯合分布相同的環境,可以分別有 D = μ₀ 與 D = 0,所以任何 reward 統計量都無法選 λ。未找到。
4. **K2 / M1**:二次模型下單步最優 λ* = (bc − ad)/(ae − bd) 及其上升條件;代理 RM 偏差局部化時 λ* 被高估;minimax-robust λ 隨偏差上界單調不增。未找到。最近的是 PURE Thm 1(誤差上界,非 λ),以及 DATC 式 (10)(無偏差假設下的局部增益 ≥ 0)。
5. **R1 / P1**:G = 4 的群組 std 使有效 λ 膨脹 κ = (G−1)/(G−2) = 1.5、局部信用為 3 自由度 Student-t;pooled std 給 κ = ν/(ν−1),ν = B(G−1)。未找到任何導出這類式子的工作。補救手段(lagged、pooled 尺度)見第 2 節。
6. **梯度空間的描述性發現**:reward 空間尾段集中度 0.50 vs placebo 0.17,映到 LoRA 梯度空間 0.57 vs 0.28,且放大量(+0.19)與 placebo 相同。這種「同一 placebo、跨兩個空間比較集中度」的分析未找到;DATC C.5 只比較增益預測。
7. **`local_only` 尾段縮放**:只對已知 RM 尾段偏差的時段降權局部項、保留整段項。未找到。
8. **Box-constrained projection 作用在 NFT optimality probability 上**:以 min Σq(w − cand)² s.t. 0 ≤ w ≤ 1、Σ q w = w_global 保持整段平均。數學原語已知,但在 NFT 或 diffusion credit 的應用未找到。最近的是 DATC 的 KL/softmax 版(作用在乘法權重,不可變號)。
9. **Weighted(mass-aware)double centering**:未找到雙向置中的加權版本。相關的面積正規化有 SCANNER 式 (7) λN/|M_i|·1/|Ω_{i,m}|,以及 SpatialFlow-GRPO 的 region aggregation power β。
10. **Phase IV 問題 1(reward 空間投影何時與 KᵀK 交換)**、**問題 4(最優時間信用強度的不可識別性)**、**問題 6(有界 RM 偏差下保證改進的穩健信用估計)**:未找到。
11. **ACE-Step / 文字生成音樂上的 DiffusionNFT 時間信用**:未找到。MORPH 是音樂,但用 PPO 式 clipped objective 加 counterfactual branching,不是 NFT;RLinf 的 NFT 時間信用是影片。

---

## 3A. 本審查自行推導的恆等式(影響所有新穎性判斷;請先讀)

以下推導是本審查自己做的,不是任何論文的原文;只用 brief 中的定義。

記 m_k = mean_g' r_{g',k}(第 k 秒的組內平均),m = mean_{g,k} r = mean_g R_g,σ = 群組 std(R)。則

- a_g = (R_g − m)/σ,
- ℓ_{g,k} = (r_{g,k} − R_g − m_k + m)/σ,

所以

**a_g + λ·ℓ_{g,k} = (1 − λ)·a_g + λ·(r_{g,k} − m_k)/σ。**

意義:

1. A6 等於「整段 advantage」與「逐秒的組內相對 advantage(r_{g,k} − m_k)/σ」的**凸組合**。λ = 1 時,A6 就是逐位置的 group-relative advantage。
2. 文獻中大量使用「逐位置(逐幀、逐區域、逐 step、逐 turn)組內置中」的 local advantage,也大量使用「global 與 local 的凸組合或相加」。例子有 LongCat-Video-Avatar 1.5 式 (1)、RLinf `grpo_video` 的 `frame` 模式、ImageDoctor 式 (5)、CAST 式 (6)、SCANNER 式 (6)(9)、SpatialFlow-GRPO 式 (5)(6)、When-FG 式 (3.3)、Euphonium。因此 **A6 的式子和這些方法落在同一個二參數族 span{a_g, ℓ_{g,k}} 附近**。
3. A6 和這些文獻真正的數學差異只剩兩點:
   - (i) A6 的局部 reward 對時間的平均正好等於整段 reward(同一個 RM)。
   - (ii) A6 的分母是**共用的整段 std**,不是逐位置 std σ_k。
   只有同時滿足 (i)(ii),才會對任意 λ 都有「時間平均 = a_g」「每秒的組內平均 = 0」。找到的論文全部用逐位置 std,或用另外一個 global RM,所以兩個性質一般都不成立。
4. 投稿時不宜把「double centering 的 advantage 式子」本身當作新穎性主張。比較可守的主張有三類:
   - (i)(ii) 帶來的 ANOVA 交互項解讀與「保留整段 advantage」的精確性;
   - 在 NFT 的 optimality probability 上加 box projection;
   - K1、K1-c、K2、M1、R1、P1 這組理論。

---

## 4. (a)–(g) × 論文矩陣

記號:是 / 部分 / 否 / 未讀到。

- (a) 雙向置中後加到 group advantage
- (b) 保留整段 advantage 或 box 約束
- (c) reward 空間 vs 參數梯度空間
- (d) λ 理論、不可識別性或退火
- (e) group std 對局部信用的影響
- (f) 局部信用 vs hacking 或有偏 RM
- (g) 內容時間 × noise 的二維信用

| 論文 | (a) | (b) | (c) | (d) | (e) | (f) | (g) |
|---|---|---|---|---|---|---|---|
| SpatialFlow-GRPO 2606.26872 | 部分(單向逐區域 z-score + 凸組合) | 否 | 否 | 部分(α cosine warmup、掃描) | 否 | 部分(局部 advantage 放大雜訊) | 否 |
| When-FG helps/hurts 2610.35497 | 部分(A^out + λ·逐 turn 單向 z-score) | 否 | 否 | 部分(λ 衰減到 0,經驗) | 否 | **是**(固定 λ → PRM hacking) | 否 |
| MORPH(Zenodo) | 否 | 否 | 部分(梯度 cos/bias/var vs MC 參考) | 部分(固定混合 γ_CF = .85) | 部分(4 種尺度比較、無偏命題) | 部分(訓練 vs held-out judge 差距、LCB) | **是**(flow step × section) |
| RLinf NFT 影片(程式) | 否(`frame` 單向;`video` 對總平均) | 否 | 否 | 否 | 部分(只提供逐幀 vs 整組 std 選項) | 否 | 否 |
| SCANNER / TextDART 2610.20794 | 部分(逐 target 單向 z-score + 凸組合) | 否 | 否 | 部分(noise-aware ω_k vs 固定 / 線性消融) | 部分(正規化粒度消融) | 否 | **是**(noise level × 空間位置) |
| LongCat-Video-Avatar 1.5 2605.26486 | 部分(逐時間分段單向置中) | 否 | 否 | 否 | 部分(σ^max,僅設計) | 否 | 否 |
| DATC 2610.32772 | 部分(只有列內標準化) | **是**(mean = 1、box [1/λ, λ]、KL 最優) | 部分(式 A15/A16、C.5 LoRA 驗證) | 部分(λ 上限 + 自適應溫度、局部增益 ≥ 0) | 否 | 否 | 否 |
| TVRL 2610.01973 | 否(乘法、單純形權重) | 部分(Σw = 1,不可變號) | 部分(B.7 變異數 / N_eff,明說不含共享參數) | 部分(粒度的 bias–variance 論證) | 否 | 部分(1×1 不穩) | 否 |
| ReCAST 2609.13425 | 否(乘法 Sinkhorn,軸為 reward × noise) | 部分(行列邊際) | 否 | 部分(Rényi gain 決定權重) | 否 | 部分(動機提到 hacking) | 部分(只有 noise 軸) |
| OmniNFT 2605.12480 | 否 | 否 | 部分(逐層梯度分析與 surgery) | 部分(λ = 1.5 消融) | 否 | 否 | 否 |
| ReSC / SGA-Flow-GRPO 2609.32340 | 否(乘法 S·A) | 否 | 部分(A.2 一階一致性;A.3 影像空間梯度) | 部分(溫度 τ 消融) | 否 | 部分(弱;背景吸收 reward 梯度) | 否 |
| CAST 2609.39441 | 部分(逐 atom 單向 z-score) | 部分(heatmap 單位均值 → 空間平均 = Σ atom adv) | 否 | 否 | 否 | 否 | 否 |
| HALO 2502.06812 | 否 | 否 | 否 | 否 | 否 | 否 | 否 |
| ImageDoctor / DenseFlow-GRPO 2510.01010 | 部分(逐像素單向 z-score) | 否 | 否 | 否 | 否 | 否 | 否 |
| ViPO 2511.18719 | 否(乘法 M(p)·A) | 否 | 部分(僅主張可避免混號干擾) | 否 | 否 | 否 | 否 |
| DenseDPO 2506.03517 | 否 | 否 | 否 | 否 | 否 | 否 | 否 |
| Stepwise-Flow-GRPO 2603.28718 | 部分(逐 step 單向置中 + 共用 std) | 否 | 否 | 否 | 部分(joint vs per-step std 的取捨) | 部分(弱) | 否 |
| TempFlow-GRPO 2508.04324 | 否 | 否 | 部分(逐 timestep 梯度尺度項) | 部分(noise-aware 權重) | 否 | 否 | 否(只有 noise 軸) |
| CoCA 2505.19196 | 否 | 部分(Σ_t R̂ = r) | 否 | 否 | 部分(只定義正規化) | 否 | 否 |
| OTCA 2604.19234 | 否 | 部分(單純形權重) | 部分(MGDA 上界,假設方向相同) | 否 | 否 | 否 | 否 |
| Euphonium 2602.04928 | 部分(逐 step process z-score + outcome) | 否 | 未讀到 | 未讀到 | 未讀到 | 未讀到 | 否 |
| π-StepNFT 2603.02083 | 否 | 否 | 否 | 否 | 否 | 否 | 部分(環境時間 × 去噪步) |
| Fine-Grained RLHF 2306.01693 | 否 | 否 | 否 | 部分(RM 權重 w_k 取捨) | 否 | 部分(RM 互相競爭) | 否 |
| ABC(Dense Reward for Free)2402.00782 | 否 | **是**(重分配保持最優策略) | 否 | 否 | 否 | 否 | 否 |
| Segment-level reward 2501.02790 | 部分(位置感知 mean/std,非群組) | 否 | 否 | 否 | 部分(位置感知 std) | 未讀到 | 否 |
| RTO 2404.18922 | 否 | 否 | 否 | 部分(token-wise 樣本複雜度) | 否 | 否 | 否 |
| PURE 2504.15275 | 否 | 否 | 否 | 否 | 否 | **是**(Thm 1 誤差界) | 否 |
| S2T-RLHF 2607.18258 | 否 | 部分(質量守恆) | 否 | 否 | 否 | 部分(細化放大不確定性) | 否 |
| MusicGo | 未讀到(查無) | 未讀到 | 未讀到 | 未讀到 | 未讀到 | 未讀到 | 未讀到 |

---

## 5. 逐篇總表

| # | 論文(正確標題) | 第一作者 et al.、版本與日期 | 狀態 | 程式碼 | 與我們的關係 | 閱讀深度 |
|---|---|---|---|---|---|---|
| 1 | SpatialFlow-GRPO: Where Spatial Credit Drives Image Editing | Yankai Yang et al.;2606.26872 v1 2026-06-25,v2 2026-06-26 | preprint | 未找到 | 相近但有重要差異 | method §3 全讀;消融文字 |
| 2 | When Fine-Grained Credit Assignment Helps and Hurts: Multimodal Agentic Reinforcement Learning through Video Editing | Lei Zhao et al.;2610.35497 v1 2026-10-26 | preprint | github.com/leizhao7/video-editing-credit-assignment | 相近但有重要差異 | §3.2、§5–6、App. C.1 |
| 3 | MORPH: Bi-Temporal Online Reinforcement Learning for Structure-Aware Music Flow Matching | Renwei Meng(單一作者);Zenodo v1 2026-12-02 | Zenodo preprint,非 arXiv,未經同行審查 | 紀錄未列 | 相近但有重要差異 | PDF 轉文字;method、Prop. 1–4、Table 2–3、factorial;appendix 部分 |
| 4 | RLinf(Diffusion-NFT 影片管線;系統論文為 RLinf, arXiv 2509.15965) | RLinf 團隊;程式 commit `89b0cd5f` 2026-08-19,main `5f0fa979` 2026-12-12 | 開源程式 + 文件 | github.com/RLinf/RLinf | 相近但有重要差異(實作層最接近) | 讀原始碼 `nft.py`、`advantages.py`、設定檔與文件;系統論文未讀 |
| 5 | Blame Errant Words, Not the Canvas: Defect-Aware Spatial Credit Assignment for Visual Text Generation(TextDART + SCANNER) | Sujie Hu et al.;2610.20794 v1 2026-10-14 | preprint | 只有專案頁 sujiehu.github.io/textdart-scanner | 相近但有重要差異 | §4.2 全讀;消融 |
| 6 | LongCat-Video-Avatar 1.5 Technical Report | Meituan LongCat Team;2605.26486 v1 2026-05-26 | 技術報告 | github.com/meituan-longcat/LongCat-Video | 相近但有重要差異 | 只讀 §3.3 |
| 7 | Direction-Aware Token Credit Assignment with Reward-Model Gradients(DATC) | Yikuan Hu et al.;2610.32772 v1 2026-10-23 | preprint | 只有專案頁 datc-project.github.io | 相近但有重要差異;(b)(c) 屬「已有理論、尚未應用到本設定」 | §3、App. A.2、B.3、C.5 |
| 8 | Token-Level Video Reinforcement Learning(TVRL) | Yifan Wang et al.;2610.01973 v1 2026-10-01 | preprint | github.com/YFWang1999/TVRL | 相近但有重要差異 | §3、§4.3、B.7、B.8 |
| 9 | ReCAST: Reward Credit Assignment across Timesteps for Online Diffusion Reinforcement | Yihang Chen et al.;2609.13425 v1 2026-09-11 | preprint | 未找到 | 相近但有重要差異 | §1、§3、App. A.1 |
| 10 | OmniNFT: Modality-wise Omni Diffusion Reinforcement for Joint Audio-Video Generation | Guohui Zhang et al.;2605.12480 v1 2026-05-12 | preprint | 專案頁 zghhui.github.io/OmniNFT;HF 權重頁(未核對) | 相近但有重要差異 | §3–§6.3 |
| 11 | ReSC-Flow-GRPO: Reward-Guided Spatial Credit Assignment for Flow-Based Policy Optimization(v1 標題:SGA-Flow-GRPO: Spatial Gradient-Guided Credit Assignment for Flow-GRPO) | Yunkai Yang et al.;2609.32340 v1 2026-09-26,v2 2026-12-07(改名) | preprint | github.com/Yunkai-Yang/sga_flow_grpo(v1 所列) | 相近但有重要差異 | §3、App. A.2–A.3 |
| 12 | CAST: Causal Advantage-Structured Training with Spatially Grounded Compositional Rewards for Diffusion Models | Shu Yu et al.;2609.39441 v1 2026-09-30 | preprint | 只有專案頁 opencausalab.github.io/CAST | 相近但有重要差異 | §4、Table 2、App. C |
| 13 | Harness Local Rewards for Global Benefits: Effective Text-to-Video Generation Alignment with Patch-level Reward Models(HALO) | Shuting Wang et al.;2502.06812 v1 2025-02-04,v2 2025-02-17 | preprint;排版是 ICML 模板,但未找到正式接收紀錄 | 未找到 | 相近但有重要差異 | §3、§5 |
| 14 | ImageDoctor: Diagnosing Text-to-Image Generation via Grounded Image Reasoning(含 DenseFlow-GRPO) | Yuxiang Guo et al.;2510.01010 v1 2025-10-01 | preprint | 只有專案頁 image-doctor.github.io | 相近但有重要差異 | 只讀 §4 |
| 15 | Seeing What Matters: Visual Preference Policy Optimization for Visual Generation(ViPO) | Ziqi Ni et al.;2511.18719 v1 2025-11-24,v4 2026-05-15 | CVPR 2026 poster(依 cvpr.thecvf.com 列名) | 未找到 | 相近但有重要差異 | §3.2–3.3、App. A |
| 16 | DenseDPO: Fine-Grained Temporal Preference Optimization for Video Diffusion Models | Ziyi Wu et al.;2506.03517 v2 2025-10-10 | NeurIPS 2025 Spotlight | 只有專案頁 snap-research.github.io/DenseDPO | 相近但有重要差異 | 只讀 §3.3 |
| 17 | Stepwise Credit Assignment for GRPO on Flow-Matching Models | Yash Savani et al.;2603.28718 v1 2026-03-30 | CVPR 2026 | 只有專案頁 stepwiseflowgrpo.com | 相近但有重要差異(noise 軸) | §5.1–5.2、App. C.1 |
| 18 | TempFlow-GRPO: When Timing Matters for GRPO in Flow Models | Xiaoxuan He et al.;2508.04324 v4 2025-10-15 | ICLR 2026 | 只有專案頁 tempflowgrpo.github.io | 相近但有重要差異(noise 軸) | §4 |
| 19 | CoCA: Step-level Reward for Free in RL-based T2I Diffusion Model Fine-tuning | Xinyao Liao et al.;2505.19196 v2 2026-08-14 | preprint | 未找到 | 相近但有重要差異(noise 軸) | 只讀 §4.2 |
| 20 | Learning to Credit the Right Steps: Objective-aware Process Optimization for Visual Generation(OTCA) | Rui Li et al.;2604.19234 v3 2026-09-04 | preprint | 未找到 | 相近但有重要差異(noise × objective) | §3.2–3.4 |
| 21 | Euphonium: Steering Video Flow Matching via Process Reward Gradient Guided Stochastic Dynamics | Ruizhe Zhong et al.;2602.04928 v2 2026-02-06 | preprint | github.com/zerzerzerz/Euphonium | 相近但有重要差異(noise 軸) | 只讀 advantage 式 |
| 22 | π-StepNFT: Wider Space Needs Finer Steps in Online RL for Flow-based VLAs | Siting Wang et al.;2603.02083 v1 2026-03-02,v3 2026-10-29 | preprint | 在 RLinf 中 | 相近但有重要差異 | §1、回饋建構附錄 |
| 23 | Fine-Grained Human Feedback Gives Better Rewards for Language Model Training | Zeqiu Wu et al.;2306.01693 v2 2023-10-30 | NeurIPS 2023 | 專案頁 FineGrainedRLHF.github.io | 相近但有重要差異 | §2 式(1)、§4.6 |
| 24 | Dense Reward for Free in Reinforcement Learning from Human Feedback(ABC) | Alex J. Chan et al.;2402.00782 v1 2024-02-01 | ICML 2024(PMLR 235:6136–6154) | github.com/XanderJC/attention-based-credit | 已有理論、尚未應用到本設定 | §3 |
| 25 | Segmenting Text and Learning Their Rewards for Improved RLHF in Language Model | Yueqin Yin et al.;2501.02790 v1 2025-01-06 | TMLR 2025(依 MLAnthology) | github.com/yinyueqin/DenseRewardRLHF-PPO | 相近但有重要差異 | 只讀 §2.3 |
| 26 | DPO Meets PPO: Reinforced Token Optimization for RLHF(RTO) | Han Zhong et al.;2404.18922 v4 2025-05-21 | ICML 2025 | github.com/zkshan2002/RTO | 已有理論、尚未應用到本設定 | §3.3、§4.2 部分 |
| 27 | Stop Summation: Min-Form Credit Assignment Is All Process Reward Model Needs for Reasoning(PURE) | Jie Cheng et al.;2504.15275 v3 2025-10-23 | NeurIPS 2025 | github.com/CJReinforce/PURE | 已有理論、尚未應用到本設定 | 摘要、§3 的 Thm 1 敘述(證明未讀) |
| 28 | S2T-RLHF: Hierarchical Credit Assignment for Stable Preference-Based RLHF | Wei Chen et al.;2607.18258 v1(API 日期 2026-05-15) | NeurIPS 2026 poster(依 neurips.cc 列名) | 只有專案頁 pasalab.github.io/S2T-RLHF | 相近但有重要差異 | §3.2、§3.5 |
| 29 | MusicGo | — | **查無**:找不到同名論文;只有同名商業 App | — | 無法判定 | — |

---

## 6. 逐篇詳細

格式:①存在 ②書目 ③狀態 ④關鍵式 ⑤程式碼 ⑥數學關係 ⑦已解決 ⑧未證明 ⑨值得研究的限制。

### 6.1 SpatialFlow-GRPO(arXiv 2606.26872)——第 1 名
- ① 存在。② Yankai Yang et al.,v1 2026-06-25,v2 2026-06-26。③ preprint。⑤ 論文 HTML 未見 repo。
- ④ 關鍵式:
  - §3.2 式 (4)(5):Â_{i,r} = (R_{i,r} − μ_{p,l})/(σ_{p,l} + ε),在「同指令、同語意標籤」的群組內標準化。
  - 式 (6):Â^mix_{i,r} = (1−α)Â^g_i + α·Â_{i,r}。
  - 式 (7):α(s) = α_min + (α_max − α_min)/2·(1 − cos(π u(s))),也就是 warmup **遞增**。
  - §3.3:同區域共用 ratio s_{i,t,r}。
  - App. A.3:群組只有 1 個樣本或變異太小時,退回 global advantage。
- ⑥ 與 A6 同族(第 3A 節),有四個差異:
  - 逐區域 std,不是共用 std;
  - global reward 來自另一個 sample-level 分數,不是局部 reward 的平均;
  - 空間軸;
  - α 遞增,我們是遞減到 0.25。
  因此它的時間(空間)平均不等於 Â^g。
- ⑦ 在影像編輯上,global–region 混合加上 warmup 優於 Flow-GRPO;Table 5 顯示只用 region advantage 不穩定。
- ⑧ 沒有 α 的選擇理論;沒有分析 std 選擇;沒有梯度空間分析。
- ⑨ 若改用共用 std,並讓 global 等於 region 平均,就成為 A6。他們觀察到的「warmup 必要」與我們的「退火」方向相反,值得對照,可能和 RM 局部偏差的時間結構有關。

### 6.2 When Fine-Grained Credit Assignment Helps and Hurts(arXiv 2610.35497)——第 2 名
- ① 存在。② Lei Zhao et al.,v1 2026-10-26,48 頁。③ preprint。⑤ github.com/leizhao7/video-editing-credit-assignment。
- ④ 關鍵式與設定:
  - §3.2 式 (3.2):A_i^out = (o_i − μ_o)/(σ_o + ε)。
  - 式 (3.3):A_{i,t} = A_i^out + λ·A^proc_{i,t},A^proc_{i,t} = (r_{i,t} − μ_t)/(σ_t + ε),其中 μ_t、σ_t 是同一 turn index 跨 rollout 的統計量。
  - 式 (3.4) 為 OPSD 的 token 級 KL。
  - App. C.1:固定版 λ = 0.5;衰減版到 update 20 為 0.5,之後 0.5[1 − (u−20)/10]³(20 < u ≤ 30),再之後只用 outcome。
  - §6.2:固定 λ 時 process reward 上升、outcome 從 update 30 後下降,44.1% rollout 被截斷(outcome-only 為 0.3%)。
  - §5.2:overall 分數 0.284 → 0.413(outcome-only GRPO)→ 0.447(衰減 λ);Fine Cut 相對增益 45.4%。
- ⑥ 模板 c = a + λℓ 相同,有三個差異:
  - 局部項只做單向(逐 turn)置中,用逐 turn std;
  - process reward 來自獨立的 PRM,不是 outcome 的分解;
  - LLM agent 的 turn,不是音樂秒數。
  若 r_proc = r_{g,k} 且 σ_t = σ,則 a + λ·(列置中)= (1+λ)a + λℓ,仍落在 A6 同族。
- ⑦ 經驗上證明「固定 λ 的細粒度信用會導致 hacking,衰減 λ 可以緩解」,並發現長 horizon 任務獲益最大。
- ⑧ 衰減時點與形狀沒有理論;沒有 λ 的可識別性分析。
- ⑨ 最直接支持我們 (d)(f) 的經驗前例。我們的 K2/M1 可以作為它缺的理論。

### 6.3 MORPH(Zenodo,10.5281/zenodo.24751671)——第 3 名
- ① 存在,Zenodo 紀錄附 `MORPH_arXiv.pdf`(1.1 MB)。② Renwei Meng(單一作者,Anhui University),v1 2026-12-02。③ Zenodo preprint,CC BY 4.0,未見同行審查。⑤ 紀錄未列程式碼。
- ④ 關鍵式:
  - 式 (7):section factorization π(z_{k+1}|s_k) = Π_b π_{k,b}(S̃_b z_{k+1}|s_k),每個區塊的均值讀整段 latent。
  - 式 (9):階層 utility R_d = λ^G_d r^G_d + Σ_q λ^L_q r^L_{q,d} + λ^T_q r^T_{q,d};分配到 section b 時,用音樂距離核 κ(b,q)。
  - 式 (10):Nash welfare 加 LCB。
  - 式 (11):只重抽目標 section 的 noise,未來 noise 共用。
  - 式 (12):A^{(j,b)}_{k,CF} = (U^{(j,b)}_k − B^{(−j,b)}_k)/(c^T_old + ε),B 是 leave-one-out 平均,c^T_old 是只由先前批次算出的 task 尺度。
  - 非分支座標用「section-wise group advantage A^grp_n」,本文未給明式。
  - 式 (13) 自適應選點;式 (14) 混合目標,γ_CF = .85,w_r = min{4,(KBq)^{−1}}。
  - Prop. 3:lagged 尺度不引入與動作相關的 baseline 項。
  - Table 2:no-norm、current-branch std、LOO std、lagged scale 四種尺度,對 128 分支 MC 參考的梯度 cos 為 .982/.944/.971/.986,bias 為 .041/.126/.067/.038。
  - Factorial:Structure 從 terminal .541;music-time only .585;joint .627;交互 +.026 [.002, .050](p = .033);相對梯度變異 1.00/.83/.76/.49。
  - 目標 section 干預有 9%–31% latent 變化溢出到 section 外。
- ⑥ 第 (g) 項「內容時間 × noise 時間」的二維信用在**音樂**上已做過。方法完全不同:counterfactual 分支 + LOO + PPO 式 clipping,不是 NFT,也沒有雙向置中或 λ 混合。
- ⑦ 雙軸信用的互補性(交互項)、counterfactual 定位的準確率(73.4% vs oracle 81.1%)。
- ⑧ 本審查**無法查證**:其訓練 judge(MQ-Prod-v2、SecConformer-v3、TransPair-v2、XLSR-SingCTC-v1)與人評規模(320 位評審)。單一作者、無程式碼、未經審查,可信度未知。
- ⑨ 對我們的威脅主要在「首個雙時間音樂信用」類宣稱:投稿不可再宣稱首創 dual-time music credit。它的 Table 2 正規化比較,可與我們的 R1/P1 做理論互證。

### 6.4 RLinf 的 Diffusion-NFT 影片管線(程式)——第 4 名
- ① 程式存在。系統論文 RLinf(arXiv 2509.15965)本次未讀;影片逐幀 NFT 只見於程式與文件。② RLinf 團隊;`advantages.py` 的 `compute_grpo_video_advantages` 與 `wan22_ti2v_5b_nft_video_ocr.yaml` 於 commit `89b0cd5f`(2026-08-19,"feat(generation): add video generation RL pipeline (#1393)")加入。③ 開源。⑤ github.com/RLinf/RLinf。
- ④ 實作(main `5f0fa979`):
  - `rlinf/algorithms/advantages.py::compute_grpo_video_advantages`:rewards 形狀 [num_steps(幀塊), B]。
    - `advantage_mode="frame"`:(r − mean_g)/std_g,逐幀塊跨樣本。
    - `advantage_mode="video"`:(r − mean_{k,g})/std_{k,g},整組共用。
  - `rlinf/algorithms/diffusion/nft.py`:
    - `compute_nft_loss` 內 `_align_nft_signal` 把逐位置 advantage 對齊到 per-position energy;
    - `_postprocess_advantages`:clamp(A, ±c) 後 (A + c)/(2c);
    - `_get_nft_reduce_dims`:`action_level` 保留位置維、`chunk_level` 全部平均;
    - `_compute_nft_weight`:`adaptive` 為逐位置 1/mean|pred − target|(stop-grad)。
  - 設定:`adv_type: grpo_video`、`advantage_mode: video`、`reward_type: action_level`、`nft_gather_type: action_level`、`adv_clip_max: 5.0`、`nft_weight_mode: adaptive`、`group_size: 8`。
- ⑥ 「NFT 的 w 隨內容時間變」在程式層級已存在,映射式與我們完全一致。差異有三:
  - 沒有雙向置中:`frame` 模式 = A6(λ=1)但用逐幀 std;`video` 模式含 row 與 column 主效應,不保留整段 advantage;
  - 沒有 λ;
  - adaptive 分母逐位置,我們是共用 detached 分母。
- ⑦ 提供可直接比較的開源基線。
- ⑧ 沒有論文、沒有分析、沒有實驗報告。
- ⑨ 投稿時應把 RLinf 的 `frame` / `video` 兩種模式列為 baseline,並說明 A6 與兩者的代數關係。

### 6.5 SCANNER / TextDART(arXiv 2610.20794)——第 5 名
- ① 存在。② Sujie Hu et al.,v1 2026-10-14。③ preprint。⑤ 只有專案頁。
- ④ §4.2 關鍵式:
  - 式 (6):A_{i,m} = (r_{i,m} − r̄_m)/max(σ^r_m, δ),逐 target 跨樣本。
  - 式 (7):A^reg_i(p) = (λN/|M_i|) Σ_m [p ∈ Ω_{i,m}]/|Ω_{i,m}|·A_{i,m},面積正規化,背景為 0。
  - 式 (9):ω_k = (ñ_k − min ñ)/(max ñ − min ñ),A_{i,k}(p) = ω_k A^glob_i + (1 − ω_k) A^reg_i(p),其中 ñ_k 為 transition noise std 的 running min。
  - 式 (10):target 級 ratio。
  - 式 (11):目標函數,KL 對背景加權。
  - §5.5 消融:noise-aware 排程優於固定與線性;token 級正規化會振盪;逐區域正規化會過度放大短文字錯誤。
- ⑥ 二維信用 c(i,k,p) = ω_k·global + (1−ω_k)·local(p),與我們 Phase IV 問題 5 的 c(i,k,τ) = a_i + λ(τ)ℓ_{i,k} 函數形式相同(空間版,凸組合)。局部項為單向置中加逐 target std。
- ⑦ 「早期 noise 大時用 global、後期用 local」的經驗排程有效。
- ⑧ 排程沒有理論;未分析與內容時間的交互。
- ⑨ 我們若宣稱 λ(τ),需與 SCANNER 式 (9) 對照。可以主張的差異是音樂時間、NFT、交互項,以及 λ(τ) 的理論。

### 6.6 LongCat-Video-Avatar 1.5(arXiv 2605.26486)
- ① 存在。② Meituan LongCat Team,v1 2026-05-26。③ 技術報告。⑤ github.com/meituan-longcat/LongCat-Video。
- ④ §3.3 關鍵式:
  - 式 (1):Â^i_{k,j} = (r^i_{k,j} − μ_{k,j})/σ^max_{k,j},第 j 個時間分段;σ^max 為「最大群組 std」穩定化。
  - 式 (2):Â^i_{total,j} = Σ_k w_k Â^i_{k,j},逐分段 advantage 用於 diffusion policy optimization。
- ⑥ 等於 A6 在 λ=1、分母為 σ^max 的版本(影片)。沒有整段項,也沒有交互項的解讀。
- ⑦ 工業級影片模型以逐幀信用處理局部瑕疵。⑧ 沒有消融細節(僅讀 §3.3)。⑨ 可作為「λ=1 端點」的外部前例。

### 6.7 DATC(arXiv 2610.32772)
- ① 存在。② Yikuan Hu et al.,v1 2026-10-23,28 頁。③ preprint。⑤ 只有專案頁。
- ④ 關鍵式:
  - §3.2 式 (4)–(7):d_t 為 RM 梯度在 sampled-action 方向的投影。
  - §3.3 式 (8)(9):max_{w≥0, Σw=T} (A/T)Σ w_t d_t − (τ/T)Σ w_t log w_t ⇒ w* = T·softmax(Ad/τ),Ã_t = A w_t。
  - 式 (10):局部增益 ≥ 0。
  - 式 (11) 與 B.3 式 (B7)–(B9):列內標準化 d̂_t = (d_t − d̄)/κ,w ∈ [1/λ, λ],λ = 4。
  - App. A.2 式 (A15)(A16):Δℓ_t = (ηA/T)Σ_u w_u L_t L_uᵀ k_u,共享參數經 L_t L_uᵀ 耦合位置。
  - App. C.5:LoRA 一步更新的參數空間一階增益 P = hᵀ(θ_D − θ_G),與獨立 logit 預測 X 的 Spearman .619、Pearson .589、R² .347,100 批全部 X > 0、P > 0。
- ⑥ (b):mean 保持加 box 已做過,但為乘法權重、KL / softmax,不可變號;我們是加法交互項加歐氏投影,可在逐秒改變 w 相對 0.5 的方向。
  (c):寫出 credit → 參數更新的耦合矩陣(類 NTK Gram),並在 LoRA 空間做實證。
- ⑦ 證明了在獨立 logit 代理模型下的局部改進。⑧ 共享參數下的保證未證明(作者自承)。
- ⑨ 我們 Phase IV 問題 1(投影與 KᵀK 是否交換)正是 DATC 未處理的部分,可引用為動機。

### 6.8 Token-Level Video RL(TVRL,arXiv 2610.01973)
- ① 存在。② Yifan Wang et al.,v1 2026-10-01。③ preprint。⑤ github.com/YFWang1999/TVRL。
- ④ 關鍵式:
  - 式 (3):w_{i,j,g} = Agg_Γ(|∇_ξ R_{i,j}|)_g 正規化到 Σ_g = 1。
  - 式 (4):A_i 為群組 z-score,用 population std。
  - 式 (5)(6):ℓ = Σ_g w u,ρ = exp(Δℓ),clipped surrogate。
  - 式 (7):梯度 ∝ −Â_i ρ Σ_g w ∇u。
  - B.7 式 (B8)(B9):在 Σu_f² ≤ B 下,u_f ∝ c_f 最優。
  - 式 (B11):tr Cov ≈ A² Σ w_g² tr Cov(h_g),N_eff = 1/Σw²,推得粒度存在中間最優。
  - Table 3:uniform 54.54、frame 56.47、7×7 57.08、3×3 57.69、shuffled 53.70、DINOv2 55.48;B.8:1×1 為 55.10 且不穩。
- ⑥ 乘法、非負、單純形權重:不改變正負號,也不做組間置中。它的 credit map 在所有去噪步 t 都相同,所以 (g) 為否。
- ⑦ reward 自身梯度導出的時空 routing 有效;placebo(shuffle)對照顯示位置正確才重要。
- ⑧ B.7 明說未證明共享參數生成器會實現理想配置。⑨ 與我們的 K1 互補:他們談配置最優,我們談方向偏差與旋轉。

### 6.9 ReCAST(arXiv 2609.13425)
- ① 存在。② Yihang Chen et al.,v1 2026-09-11。③ preprint。⑤ 未找到。
- ④ 關鍵式:
  - §1 式 (1):r_t(x_0, c) = Σ_i T·W_{i,t} r_i,Σ_t W_{i,t} = λ_i,Σ_i W_{i,t} = 1/T。
  - §3.2 式 (4)–(7):Rényi discriminability 的逐 step 增益 ΔD_{i,t},可 telescope。
  - Thm 3.1 式 (10):dD_α/dt = −(g²/2)·α·E[‖∇ log ratio‖²] ≤ 0。
  - §3.4 式 (13)–(19):K = exp(normalized gain),KL 投影到運輸多面體,用 Sinkhorn 求 W* = a_i K_{i,t} b_t。
  - App. A.1:建在 DiffusionNFT 上,r_t 為逐 timestep 的 optimality probability。
- ⑥ 「同時滿足行、列兩個邊際」在結構上與雙向置中相似,但有三點不同:乘法(Sinkhorn)而非加法殘差;軸為 reward × 去噪 timestep;不是樣本 × 內容位置。
- ⑦ NFT 上的逐 timestep 信用。⑧ 代理生成器 π⁺ 的誤差只給 O(√KL) 界。
- ⑨ 可作為「NFT + 逐 noise timestep 權重」的前例。我們的雙時間版本可與它組合比較。

### 6.10 OmniNFT(arXiv 2605.12480)
- ① 存在。② Guohui Zhang et al.,v1 2026-05-12。③ preprint。⑤ 專案頁;搜尋顯示 HF 有權重與腳本,本審查未核對。
- ④ 關鍵式:
  - §3 式 (3)–(6):NFT 損失,r = 1/2 + 1/2·clip(A, −1, 1),A 的分母 Z_c 可為 global std。
  - §5.1 式 (7):Ã_v = A_v + A_av,Ã_a = A_a + A_av,依模態路由 advantage。
  - §5.2 式 (8)(9):淺層音訊 KV 部分 stop-grad,α_s = 0.1。
  - §5.3 式 (10)(11):w_i = 1 + λ·minmax(s_i),s_i 為後段去噪步、深層 V2A attention 的聚合。
  - §5.4 式 (12):L = (1/Σw) Σ_i w_i L^(i)_video + L_audio。
  - §6.3:λ = 1.5 最佳。
- ⑥ NFT 上的「逐 token 損失權重」,但 optimality probability r 仍是每樣本一個純量,不是逐位置的 w,也沒有置中。
- ⑦ 模態級路由、層級梯度隔離。⑧ λ 無理論。⑨ 其「梯度不平衡」分析屬參數空間觀察,可與我們的梯度空間發現對照。

### 6.11 ReSC-Flow-GRPO / SGA-Flow-GRPO(arXiv 2609.32340)
- ① 存在。v1 標題為 SGA-Flow-GRPO,v2 改名為 ReSC-Flow-GRPO;起始清單中的「SGA-Flow-GRPO」即此篇。
- ② Yunkai Yang et al.,v1 2026-09-26,v2 2026-12-07。③ preprint。⑤ github.com/Yunkai-Yang/sga_flow_grpo(v1 所列)。
- ④ 關鍵式:
  - §3.2 式 (6)(7):逐 token 的 log-likelihood 與 ratio。
  - §3.3 式 (8)–(11):G = ‖∇_{x0} R‖₂,MAD 標準化,S = σ(−G̃/τ)。
  - 式 (12):Ŝ^i = Â^i·S^i 進入 clipped objective;Alg. 1 中 Ŝ 對所有 t 相同。
  - App. A.2 式 (22)–(25):不加權時,token 級梯度 = transition 級梯度 / L。
  - App. A.3 式 (26)–(36):區域 RMS 梯度與局部 reward 改進。
- ⑥ 乘法空間權重,S ∈ (0,1),同號;沒有置中,也不保留整段平均。
- ⑦ 免分割器的空間信用。⑧ 反向梯度加權的合理性屬假說(式 28)。⑨ 「reward 梯度大的區域 ≠ 語意重要」的觀察,與我們「RM 尾段偏差」同屬 RM 敏感度偏差。

### 6.12 CAST(arXiv 2609.39441)
- ① 存在。② Shu Yu et al.,v1 2026-09-30。③ preprint。⑤ 只有專案頁。
- ④ 關鍵式:
  - §4.3 式 (6):Â^{(i)}_k = clip((s^{(i)}_k − μ^{(k)})/(σ^{(k)} + ε), −5, 5),逐 atom 跨樣本。
  - 式 (7):M^{(i)}_p = clip(Σ_k Â_k w_{k,p}, −5, 5),heatmap 正規化為單位空間均值。
  - 式 (8)(9):逐 patch ratio 的 clipped objective。
  - Table 2:per-atom 85.12;spatial 84.91;shuffled 85.00;CAST 85.95(G2 Overall)。
- ⑥ 逐 atom 單向置中後投影到空間,可正負抵消;沒有雙向置中。有 placebo(shuffle)對照。
- ⑦ 原子化 reward 加空間接地。⑧ 無理論。⑨ 「逐屬性置中」等同我們的 column centering。

### 6.13 HALO(arXiv 2502.06812)
- ① 存在。名稱與起始清單的猜測不同:它不是 hierarchical advantage,而是 patch reward 加 Gran-DPO。
- ② Shuting Wang et al.,v1 2025-02-04,v2 2025-02-17。③ preprint;ICML 模板,但未找到接收紀錄。⑤ 未找到。
- ④ 關鍵式:
  - §3.2 式 (5)(6):patch RM 由 GPT-4o 蒸餾。
  - §3.3 式 (7):影片級 Diffusion-DPO。
  - 式 (8):patch DPO,F(p^w, p^l) ∈ {1, 0, −1} 允許 patch 勝負與整段相反。
  - 式 (9):L = ω(v^w, v^l)·l_video + Σ_{ij} ω(p^w_{ij}, p^l_{ij})·l_patch。
  - §3.2 明說**不沿時間切段**。
- ⑥ global 加 local 的相加損失,屬於 DPO,只有空間;與 A6 只有概念相近。⑦ patch 與整段偏好可以不一致。⑧ 無理論。⑨ 無。

### 6.14 ImageDoctor / DenseFlow-GRPO(arXiv 2510.01010)
- ①② Yuxiang Guo et al.,v1 2025-10-01。③ preprint。⑤ 只有專案頁。
- ④ §4 關鍵式:
  - 式 (4):s_t(h,w) = sg[r_t]·p_{h,w}/sg[p_{h,w}]。
  - 式 (5):Â(h,w) = (R_D − mean_i R_D)/std_i R_D,R_D = R + R_P(h,w)。
  - 式 (6):objective。
- ⑥ 逐像素單向置中加逐像素 std;等於 A6(λ=1)的空間版,但分母不同,且多了 global R。⑦⑧⑨ 只讀 §4,不判定。

### 6.15 ViPO(arXiv 2511.18719)
- ①② Ziqi Ni et al.,v1 2025-11-24,v4 2026-05-15。③ CVPR 2026 poster(依搜尋到的 cvpr.thecvf.com 頁面)。⑤ 未找到。
- ④ §3.3 關鍵式:
  - 式 (7):逐 latent 位置的 clipped objective。
  - 式 (8):A^p_i = M(p)·A_i;影片的 M 為逐幀圖對齊成時空體。
  - 作者主張乘法可以「避免混號 reward 的梯度干擾」,但沒有分析。
- ⑥ 乘法、同號、與 reward 無關的感知先驗圖。與 A6「允許逐秒變號」的設計哲學相反。
- ⑨ 它的「混號干擾」主張正好是我們 (c) 可以檢驗的命題。

### 6.16 DenseDPO(arXiv 2506.03517)
- ①② Ziyi Wu et al.,v2 2025-10-10。③ NeurIPS 2025 Spotlight。⑤ 只有專案頁。
- ④ §3.3 式 (7):L = −E log σ(−β Σ_f l_f·(s(x⁰)_f − s(x¹)_f)),l_f ∈ {−1, +1} 為 1 秒段落偏好;超過 60% 的配對同時有勝與負段落。
- ⑥ 段落級 DPO:只有局部,沒有整段項與置中。⑦ 段落標記可用 VLM 取代人工。⑨ 無。

### 6.17 Stepwise-Flow-GRPO(arXiv 2603.28718)
- ①② Yash Savani et al.,v1 2026-03-30。③ CVPR 2026。⑤ 只有專案頁。
- ④ 關鍵式:
  - §5.1:以 Tweedie 估計 r_t = R(x̂_0(t))。
  - §5.2:g_t = r_{t−1} − r_t,可 telescope。
  - 式 (5) 與 App. C.1 式 (24):Ã_t = (g_t − μ_t)/σ_global,逐 step 置中,std 跨 step 與軌跡共用;作者明說逐 step std 會「人為放大」小增益 step 的雜訊。
- ⑥ noise 軸的「單向置中 + 共用 std」,與我們「共用整段 std」的動機相同(避免逐位置 std 放大),但沒有理論。
- ⑨ 為 R1/P1 提供經驗前例。

### 6.18 TempFlow-GRPO(arXiv 2508.04324)
- ①② Xiaoxuan He et al.,v4 2025-10-15。③ ICLR 2026。⑤ 只有專案頁。
- ④ 關鍵式:
  - §4.1.1 Def. 1 與 Thm 1:trajectory branching,ODE-SDE-ODE 的信用定位。
  - §4.1.2 式 (7):loss 權重 Norm(σ_t√Δt)。
  - §4.2 式 (8)–(10):逐 timestep 梯度尺度項。
  - §4.3:seed group,依 prompt 與初始 noise 分組。
- ⑥ 只有 noise 軸。⑨ seed group 屬區組化設計,與我們以 prompt 分組的置中可並用。

### 6.19 CoCA(arXiv 2505.19196)
- ①② Xinyao Liao et al.,v2 2026-08-14。③ preprint。⑤ 未找到。
- ④ §4.2 式 (13):R̂(s_t, a_t) = w_t r(x_0),w_t 來自 latent 相似度進展。式 (15):Σ_t R̂ = r ⇒ 期望梯度不偏。
- ⑥ noise 軸的守恆重分配,屬 (b) 類。⑨ 無。

### 6.20 OTCA(arXiv 2604.19234)
- ①② Rui Li et al.,v3 2026-09-04。③ preprint。⑤ 未找到。
- ④ §3.2:w^i_t = (max(0, ΔS_t) + ε)/Σ(…)。§3.3:min ‖Σ c_k A_k‖² 的 MGDA 上界,假設梯度方向相同而化為純量問題,加上探索偏置;Ã^i_t = w^i_t Σ_k c^i_k A^i_k。
- ⑥ noise × objective 軸。它「梯度方向相同」的假設,恰是我們 (c) 指出不成立的情形。

### 6.21 Euphonium(arXiv 2602.04928)
- ①② Ruizhe Zhong et al.,v2 2026-02-06。③ preprint。⑤ github.com/zerzerzerz/Euphonium。
- ④ A_{k,i} = (r_p(X^i_k, t_k) − μ^k_p)/σ^k_p + (r_o − μ_o)/σ_o,逐去噪步。**只讀到 advantage 式**,其餘未讀。
- ⑥ noise 軸的「outcome + 逐步單向 z-score」相加。

### 6.22 π-StepNFT(arXiv 2603.02083)
- ①② Siting Wang et al.,v1 2026-03-02,v3 2026-10-29。③ preprint。⑤ 在 RLinf 中(commit `fb548f8a`,2026-04-01)。
- ④ §1 明列「環境時間 vs 去噪時間」兩層信用;回饋建構附錄式 (63):r_i = 1/2 + 1/2·clip(A_i/Z, −1, 1),A_i 可為 GRPO 或逐步 GAE,Z = 3。
- ⑥ NFT 加逐(環境)步 advantage 的前例,但屬序列決策,不是單一樣本內的內容時間。

### 6.23 Fine-Grained RLHF(arXiv 2306.01693)
- ③ NeurIPS 2023。④ §2 式 (1):r_t = Σ_k Σ_j 1(t = T^k_j)·w_k R_{φk}(x, y, j) − β log(P_θ/P_init),多 RM、逐段 dense reward 進 PPO/GAE。§4.6:多個 RM 互相競爭、彼此取捨。
- ⑥ 逐段 reward 的經典前例;沒有群組置中、沒有整段保留。

### 6.24 ABC: Dense Reward for Free(arXiv 2402.00782)
- ③ ICML 2024。⑤ github.com/XanderJC/attention-based-credit。
- ④ §3.1 式 (7):R̂ = α_{I(s')}·r_C + R,用 RM attention 重分配。§3.2 Prop. 3.1:對 R̂ 最優 ⇒ 對 R 最優(potential-based shaping 類)。
- ⑥ 屬 (b) 的「保持最優策略」理論前例。若要主張 box projection 保持整段最優性,可援引此類論證。

### 6.25 Segment-level reward(arXiv 2501.02790)
- ③ TMLR 2025(依 MLAnthology)。⑤ github.com/yinyueqin/DenseRewardRLHF-PPO。
- ④ §2.3:位置感知正規化 r ← (r − Mean(p))/Std(p),Mean 與 Std 對 log p 回歸(式 6),由校準集估計。
- ⑥ 「逐位置置中加逐位置 std」的非群組版本;屬 column centering 前例。

### 6.26 RTO(arXiv 2404.18922)
- ③ ICML 2025。⑤ github.com/zkshan2002/RTO。
- ④ §3.3 Prop. 3.2:token-wise reward 的樣本複雜度優於 sentence-wise;§4.1 Thm 4.2;§4.2 以 DPO 隱式 token reward 進 PPO。
- ⑥ 「細粒度何時有理論好處」的 LLM 版理論;假設 reward 本身逐 token 可識別,與我們 K1-c 的不可識別設定相反。

### 6.27 PURE(arXiv 2504.15275)
- ③ NeurIPS 2025。⑤ github.com/CJReinforce/PURE。
- ④ §3 min-form return 定義;Thm 1:sum-form 的 Q 誤差上界隨 horizon 與 γ 放大,min-form 只受單步誤差限制(證明在 App. B,本次未讀)。
- ⑥ 與 (f) 最近的理論:「信用形式 × RM 誤差 → hacking」,但不是 λ 混合。

### 6.28 S2T-RLHF(arXiv 2607.18258)
- ③ NeurIPS 2026 poster(依 neurips.cc 列名)。⑤ 只有專案頁。
- ④ §3.2 兩階段分解(句子、再到 token);§3.5 式 (10):r_{s,t} = R^{(s)} c_{s,t},c 為 Dirichlet 均值,Σ_t = R^{(s)}。
- ⑥ 質量守恆的 (b) 類;主張過度細化會放大 reward 不確定性,屬 (f) 類經驗主張。

### 6.29 MusicGo
- 查無。查了 "MusicGo" 加 music generation / reinforcement learning、MusicGRPO / Music-GRPO,只找到同名商業 App。最接近的音樂 RL 論文是 MusicRL(2402.04229,序列級 reward)、MR-FlowDPO(2512.10264,離線多 reward DPO)、2606.21670(TTM 人偏好 reward,expert iteration + CRPO),都沒有時間信用。

---

## 7. 只掃過、未納入矩陣的相關工作

以下都只讀到摘要或片段,不做結論。

- **Flash-GRPO**(2605.15980):iso-temporal grouping,處理去噪 timestep 與 advantage 的混淆(prompt × timestep 區組)。
- **Geo-Align**(2605.23903):逐 reward 維度群組正規化後相加,用 MixGRPO 的滑動視窗。
- **G2RPO / Fine-Grained GRPO**(2510.01982):多去噪粒度。
- **TreeGRPO**(2512.08153,經 MORPH 引用)。
- **MT-GRPO**(2505.11821):turn 級 advantage。
- **ForkGRPO**(2610.19408):擴散語言模型的分叉信用。
- **DTCA**(2610.35201):擴散語言模型的去噪 token 信用。
- **FrameGRPO**(2610.26022):影片推理 MLLM,不是生成。
- **On the Policy Gradient Foundations of GRPO**(2606.29238):GRPO 梯度有效秩約 2,源自 advantage 的零和約束;屬參數梯度結構分析,但沒有局部信用。
- **Dr. GRPO**(2503.20783)與 Single-stream Policy Optimization(2509.13232):討論 std 正規化的偏差與雜訊分母,未針對局部信用。
- **MO-GRPO**(2509.22047):多目標 reward 的 variance 偏置。
- **Projection onto the capped simplex**(Wang & Lu 2015,arXiv 1503.01002):我們 box projection 的數學原語。

---

## 8. 搜尋查詢與來源紀錄

日期:2026-12-13 23:10 至 2026-12-14(台灣時間)。查詢只用論文標題、作者與技術名詞。

**WebSearch 查詢**(standard 或 extended):

1. HALO hierarchical advantage diffusion video reinforcement learning arXiv 2025
2. Token-Level Video Reinforcement Learning arXiv
3. SGA-Flow-GRPO arXiv
4. ReCAST diffusion timestep credit assignment reinforcement learning arXiv
5. OmniNFT negative-aware fine-tuning modality video region weighting
6. MusicGo reinforcement learning music generation arXiv
7. "When Fine-Grained Credit Assignment Helps and Hurts"
8. RLinf DiffusionNFT frame-level chunk-level advantage embodied VLA
9. TempFlow-GRPO timing matters GRPO flow models trajectory branching noise-aware weighting
10. "MusicGo" music generation
11. per-frame reward temporal credit assignment text-to-music diffusion reinforcement learning 2026(extended)
12. double-centered advantage interaction term group relative policy optimization token position baseline(extended)
13. DenseDPO fine-grained temporal preference optimization video diffusion segment-level
14. frame-level reward video generation GRPO per-frame advantage temporal credit flow matching(extended)
15. spatial credit map pixel-level advantage text-to-image GRPO dense reward heatmap reinforcement learning diffusion(extended)
16. music generation reinforcement learning segment-level reward temporal credit flow matching GRPO 2026(extended)
17. RLinf "NFT" algorithm github embodied flow policy reward_type chunk_level action_level
18. GRPO group standard deviation normalization small group size heavy-tailed advantage variance inflation analysis(extended)
19. ANOVA decomposition advantage per-position baseline "row and column" centering policy gradient sequence credit assignment(extended)
20. S2T-RLHF hierarchical credit assignment stable preference-based RLHF NeurIPS 2026
21. GRPO standardized advantage Student t distribution group size G degrees of freedom expected squared advantage (G-1)/(G-2)(extended)
22. fine-grained reward model reward hacking dense reward exploitation localized bias process reward diffusion "region" hacking 2026
23. ViPO "Seeing what matters" visual preference policy optimization Ni 2026 arXiv
24. MusicGRPO OR "Music-GRPO" OR "MusicGo" reinforcement learning text-to-music frame-level reward credit
25. video diffusion GRPO temporally localized advantage per-frame reward model segment credit assignment arXiv 2026 "temporal credit"(extended)
26. "Improving Text-to-Music Generation with Human Preference Rewards" 2606.21670
27. "Harness Local Rewards for Global Benefits" ICML 2025 proceedings PMLR
28. "Dense Reward for Free in Reinforcement Learning from Human Feedback" ICML 2024 PMLR Chan
29. "Segmenting Text and Learning Their Rewards for Improved RLHF in Language Model" ICML 2025
30. icml.cc 2025 poster "Patch-level Reward Models" text-to-video HALO Gran-DPO
31. "Projection onto the capped simplex" Wang Lu arXiv 2015

**直接讀取的來源**:

- **arXiv API 書目**(id_list):2502.06812、2610.01973、2609.32340、2609.13425、2605.12480、2610.35497、2603.02083、2508.04324、2609.39441、2604.19234、2603.28718、2505.19196、2610.32772、2606.29238、2610.35201、2510.01010、2610.20794、2606.26872、2605.23903、2605.15980、2602.04928、2506.03517、2306.01693、2402.00782、2404.18922、2501.02790、2504.15275、2610.19408、2503.20783、2510.01982、2607.18258、2605.26486、2511.18719、2610.26022、2505.11821。
- **arXiv HTML 全文**:
  - 2609.32340(v1 與 v2)、2609.39441、2610.01973、2605.12480、2502.06812、2609.13425、2610.35497、2610.32772;
  - 2510.01010、2610.20794、2606.26872、2604.19234、2603.28718、2508.04324、2505.19196;
  - 2605.23903、2605.15980、2602.04928、2506.03517、2603.02083、2606.29238;
  - 2402.00782、2501.02790、2504.15275、2404.18922、2607.18258、2605.26486、2511.18719、2505.11821;
  - 2306.01693(ar5iv)。
- **Zenodo**:紀錄 24751671 與附檔 `MORPH_arXiv.pdf`。
- **GitHub(RLinf/RLinf,經 GitHub API)**:
  - 檔案:`rlinf/algorithms/diffusion/nft.py`、`rlinf/algorithms/advantages.py`(main 與 `89b0cd5f`)、`examples/diffusion/config/wan22_ti2v_5b_nft_video_ocr.yaml`(main 與 `89b0cd5f`)、`docs/source-en/rst_source/examples/diffusion_nft.rst`;
  - commit 歷史。

**未能取得或未查核**:

- MusicGo:查無。
- RLinf 系統論文 2509.15965 與 RLinf-VLA 2510.06710:未讀,只讀程式。
- HALO 的正式會議收錄:未證實。
- ViPO 與 S2T-RLHF 的會議收錄:只依會議網站列名。
- PURE 的證明(App. B):未讀。
- Euphonium:只讀 advantage 式。
- 第 3 節第 2 點提到的 reward-to-go 與網路化 MARL 截斷理論:未查核。
