# NOVELTY_AUDIT(Phase IV,2026-12-14)

## 12-14 中午:U1 新穎性下修(詳見 `math/MATH_PHASE4.md` U1′)

U1(二次無偏 credit 類中沒有 UMVQUE;最佳者是用帶外乘積當 control variate)和下列古典結果等價:
- 最佳 control variate(Lavenberg–Welch、Glynn–Szechtman);
- 乘積向量線性模型的 BLUE/GLS;
- 在先驗 $\Sigma_0$ 下的 MIVQUE(Rao、LaMotte)。

「沒有 UMVQUE」是 Seely / Zmyślony 的 quadratic-subspace 定理在這個 estimand 上的具體反例。Policy gradient 方面,Cheng, Yan & Boots 2019(trajectory-wise CV)同屬 CV 框架,但(經獨立審查讀原文更正)它沒有把 causality 刪掉的項放回來,只是部分重疊。

**分類:已有理論(套用)。** 能主張的只剩:
- 把 band、A3、A6 統一成 CV 直線上的點;
- 用真實 block Gram(D1)估計 $c^*$,並做可反證的預測。

(「A6 是 CV 直線上的點」尚未證明,只對 λ 混合 band/A3 成立。)

Huber/H1 的新穎性維持低優先(使用者 12-14 指示)。

## 12-14 更新:依 Codex 獨立審查、MORPH 查證與評估面文獻重新分類

**本節優先於下文;下文保留為 12-14 凌晨版本的原始紀錄,不刪改。** 數學勘誤全文見 `math/MATH_PHASE4.md` 開頭的「勘誤」區塊。

**MORPH 已由 Codex 透過 DataCite 查證存在。** 它已經做了:
- 音樂 flow matching 上的**雙重時間 credit**(flow step × 樂段);
- 以音樂距離核分配 utility;
- leave-one-out baseline;
- lagged 尺度(Prop. 3)。

因此以下主張**全部撤回**:
- 「第一個在音樂上做 dual-time credit」;
- 「noise-level 相依的局部性」(作為方法)。

| 項目 | 凌晨版本的分類 | 12-14 狀態 | 理由 |
|---|---|---|---|
| A6 公式、逐秒 credit、退火、noise 相依混合、lagged std | 已有 | **已有**(不變) | 同下表 |
| dual-time credit(flow step × 時間) | 已有(經驗排程) | **已有,且 MORPH 在音樂上已做** | MORPH 已查證 |
| W1:Γ(t) 隨 noise 變窄,為排程提供理論 | 未找到 | **主張失效,只剩較弱的命題** | Codex 反例:中心佔比上升 ≠ 帶寬變窄(中心佔比 0.462 → 0.641,RMS 寬度卻 0.929 → 1.123)。只能主張「中心佔比單調」;帶寬排程的理論依據仍是**開放缺口**,我們目前沒有填上 |
| E4:moment restriction、無 UMVUE、效率界 | 套用未找到 | **部分撤回** | 「無 UMVUE」未證明,已撤回。保留:λ 族在帶寬模型中不是 BLUE(線性類)、帶外 J 檢定。可再證明的較弱敘述:二次型無偏類中不存在一致最佳者(見 RESEARCH_GAPS G-1′) |
| E8:偏差放大 ⇔ ℒ_b > ℒ_s | 初步未找到 | **修正後保留**(需加絕對值與正性條件) | Codex 反例(ℒ_s = 0.5、ℒ_b = −1)。修正版仍未找到等價工作,是目前**最強**的理論候選 |
| E9:逐位置 minimax 收縮 | 已有理論 | **已有,且原上界需重證** | 最壞情形為 (1−v)\|S\| + vε,原式缺依據 |
| G1:洩漏的精確分解與 GDC | 相近 | **降級** | q 可為負(反例 h = (2,−1)),投影式更正為 l − Mᵀ(MMᵀ)⁺Ml。真實梯度:初始時 A6 > perm(5/6),**2560 後只剩 2/6,中位差 −0.019**,後期洩漏不具特殊性。C3 暫停 |
| N2:逐 frame NFT 最佳解 | 相近 | **修正** | 隨樣本變動的分母會重新加權最佳解(0.5 vs 0.8) |
| C1 / C2 | 方法候選 | **只作診斷** | C1 的分母 (2B+1) 會隨 t 縮放梯度,已改用固定分母 fixD |

**評估面(12-14 新增查核)。**
- FAD∞ 在錄音數固定時仍有偏差:**已有**,見 arXiv 2612.00226(Aristorenas,2026-11-30;用 ESC-50 與 VGGish,不是音樂;提出錄音層級 bootstrap 修正)。
- FD 偏差依生成器而異、會造成排序錯誤:**已有**,Chong & Forsyth 2020;2610.07114 給出 Θ(d²/n) 偏差與樣本最優估計。
- 「低多樣性者占便宜」的方向:沒有找到明文,但可由已知結果直接推出,**原創性低**,只作為本專案評估的注意事項。

**結論。**
- 能守住的原創理論目前只剩 **E8(修正版)**,以及它可反證的預測。
- 新的研究缺口改從「細粒度 credit × 有偏 RM」與「robust estimation」兩條線重新找,見 `RESEARCH_GAPS.md` 的 12-14 更新。

**依據。**
- 6 份文獻審查(`lit/LIT_*.md`,共約 1,500 行),逐篇列出存在性、版本、式號、程式碼與閱讀深度。
- 本表只做分類。原式與出處見各 LIT 檔。

**閱讀深度的限制。**
- 全文讀過:Rubric(PDF 轉文字)、DiffusionART Prop. 1/2、Han & Hu §2–3、Greensmith Thm 11–16。
- 只讀部分章節:SpatialFlow-GRPO、SCANNER、DATC、MORPH 的關鍵式。
- 其餘多數只讀到摘要或抓取擷取,已在各檔標示。
- **「未找到」只代表在列出的查詢中沒有找到,不代表沒有人做過。**

## 結論先行

1. **原以為的「方法」幾乎都已有前例。** 包括:
   - 逐 frame / 逐區域的 group advantage;
   - 整段與局部的凸組合;
   - λ 退火;
   - 隨 noise level 改變局部權重;
   - lagged / pooled 尺度;
   - 在 ACE-Step 上跑 DiffusionNFT;
   - 修掉 NFT 的 consistency 分量;
   - 音樂上的二維(flow step × 樂段)credit。
2. **能守住的是理論與分析,不是 A6 的公式。** 在本次搜尋中未找到等價工作的有:
   - K1 / K1-c / K2 / M1;
   - R1 / P1(κ 與 t₃);
   - E8(偏差放大的充要條件);
   - E4(時間局部性寫成 moment restriction 的效率理論);
   - W1(noise level 與局部性的理論關係);
   - G1(洩漏的精確分解,含排列對照的實證)。
3. **最大的單一威脅是 MORPH**(Zenodo 10.5281/zenodo.24751671,2026-12-02):
   - 音樂 flow matching;
   - flow step × 樂段的二維信用,用音樂距離核分配 utility;
   - leave-one-out baseline;
   - lagged 尺度,並有 Prop. 3;
   - 還做了尺度正規化的梯度偏差比較。

   它是單一作者、未經審查、沒有程式碼,但時間上早於我們的公開紀錄。任何投稿都必須正面比較。

## 逐項分類

| 我們的項目 | 分類 | 最接近的既有工作(式號) | 我們真正多出的部分 |
|---|---|---|---|
| 第一次把 RL / DiffusionNFT 用在音樂 | **已有完全相同的做法** | Rubric-Based TTM(2610.03589,ACE-Step v1 + DiffusionNFT + LoRA、G = 4、batch std,附錄 A.5 式 7–8);ACE-Step 1.5(2602.00744 §4.2) | 無 |
| 逐秒 reward 當 credit | **已有** | LongCat-Video-Avatar 1.5(2605.26486 §3.3,逐 frame group-centered);RLinf(commit 89b0cd5f,逐 frame advantage 餵 DiffusionNFT,映射式相同);LoCA(2610.28035,TTS,a + δ 且 Σδ = 0) | 音樂、RM 逐秒分數 |
| A6 公式 a + λℓ(double centering) | **數學等價**於凸組合族 | a + λℓ = (1−λ)a + λ(r_k − m_k)/σ;SpatialFlow-GRPO(2606.26872 式 6);SCANNER(2610.20794 式 9) | 兩點精確保留(同一 RM、共用整段 std);NFT 上的 box projection |
| λ 退火 / 衰減到 0 | **已有** | When Fine-Grained Credit Helps and Hurts(2610.35497):λ → 0 緩解 PRM hacking;SpatialFlow-GRPO 的 α 排程 | 非零下限的理論(M1、E9) |
| λ 隨 noise level 變 | **已有(經驗排程)** | SCANNER 式 (9) ω_k(transition noise);MORPH 的二維信用 | **W1:排程的理論依據**(後驗影響核隨 noise 變窄)。在本次搜尋中未找到 |
| lagged / pooled std | **相近**(實作與經驗比較都已有) | MORPH 式 (12)、Prop. 3、Table 2;Rubric 用 batch std;Dr. GRPO | **P1 / R1**:κ = ν/(ν−1)、local 的 t₃ 重尾、λ 的公平換算。未找到 |
| std 正規化改變 estimand | **已有** | Dr. GRPO(2503.20783) | E6 的最佳 pooling 公式只是 limma 的套用 |
| RLOO = U-statistic = 樣本共變異數 | **已有** | Han & Hu(2610.22263 Prop. 10);Zhou et al.(2603.01162 Lemma 1) | 無,直接引用 |
| E[s] = 0 時 RLOO 不是 UMVUE | **已有** | Han & Hu Prop. 9 | 無 |
| K1 期望梯度分解 | **已有理論、未應用於本設定** | CCA(2011.09464)、HCA(1912.02503 Thm 3)的骨架;reward-to-go 截斷 | λ 同時改變方向與尺度的明式、ℒ |
| K1-c 只用 reward 統計量無法識別 | **一般事實的實例** | 「導數不由分布值決定」 | 只能稱命題或反例;且必須限定「只用 reward」 |
| K2 單步最佳 λ 與符號條件 | 標準二次最佳化骨架;未找到同式 | inexact-oracle 下降引理(Devolder–Glineur–Nesterov 2014) | 局部化偏差下 proxy λ* 偏大(K2-c) |
| M1 minimax λ 單調 | 標準(Topkis);未找到同設定 | CPI、CPO、SPIBB 的保守改善 | 時間 credit 的設定 |
| **E4** 局部性 = moment restriction;不 complete、無 UMVUE;band + cross-fit CV 達效率界;J 檢定可反證帶寬 | **已有理論(Chamberlain 1987、Newey 1990、GMM),套用在本設定未找到** | Brown & Newey 1998 未讀到全文,引用前必須確認 | 時間局部性的形式化;帶寬可檢定;λ 族不是 BLUE |
| **E8** 偏差放大 ⇔ ℒ_b > ℒ_s | **初步未找到等價工作** | Helps & Hurts 有經驗上的 PRM hacking;Gao et al. 2022 的 overoptimization | 充要條件與放大倍數 ℒ_b/ℒ_s,MC 精確吻合 |
| E7 Le Cam 不可能性 | 標準技術、新設定 | Le Cam 兩點 | 對 RM 偏差的具體構造 |
| E9 逐位置 minimax 收縮 | **已有理論** | bounded-bias minimax(Donoho 1994;Armstrong & Kolesár) | 只是套用,不能當主定理 |
| **G1** 梯度空間洩漏 δa = q 加權平均 | **相近但有重要差異** | DATC(2610.32772 App. A.2 式 A15–A16):已寫出共享參數的跨位置耦合 L_t L_uᵀ,並在 LoRA 空間驗證 | 精確分解:零和局部 credit 何時改變整段推力(充要條件 q ∝ 1);排列對照的真實梯度證據;GDC 修正 |
| N2 逐 frame NFT 最佳解 | **相近**(直接推廣) | DiffusionART(2610.12572)的 per-sample 力分解 F = 2g + (2q−1)e;DiffusionNFT 原定理 | 逐 frame 形式與後驗影響核 Γ(t) 的連結 |
| 修掉 NFT 的 consistency 分量 | **已有** | DiffusionART 的 aggregation-first G(c) | 無;若要做,只能延伸到逐 frame |
| 時間 credit 導致 reward hacking 的經驗觀察 | **已有** | Helps & Hurts;MusicRL、TuneJury 的一般 hacking | 音樂 RM 尾段偏差的具體實證(本專案) |

## 對投稿主張的影響

**不可再主張:**
- 第一次將 RL / DiffusionNFT 用於音樂;
- 逐秒 / 逐 frame credit 本身;
- A6 公式本身;
- 退火本身;
- 隨 noise 變的混合權重本身;
- pooled / lagged std 本身。

**可以主張,但每項都要經過下一輪獨立審查:**
1. 一套把時間 credit 當**梯度估計**的理論:estimand、可識別性、moment restriction、效率界,以及「λ 族在帶寬模型中不是 BLUE」。
2. **偏差放大定理**(E8),連同它可反證的預測(RM 與獨立評估器的差距隨 λ 擴大)。
3. 對既有經驗排程(SCANNER、MORPH、SpatialFlow-GRPO)提供**理論依據**(W1),並給出可估計的帶寬規則。
4. 參數空間洩漏的精確刻畫(G1),作為 DATC 的補充。

**投稿前必須補的比較:**
- MORPH;
- SCANNER 式 (9);
- SpatialFlow-GRPO 式 (6);
- Helps & Hurts 的 λ 衰減;
- DATC。
