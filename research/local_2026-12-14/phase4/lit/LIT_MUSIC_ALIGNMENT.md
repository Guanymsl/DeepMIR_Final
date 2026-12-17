# 文獻審查:音樂與音訊生成的偏好對齊、RL、局部/時間評分

日期:2026-12-14。範圍:音樂與音訊生成的 RLHF / DPO / GRPO / DiffusionNFT、音樂 RM 與偏好資料集、逐秒/局部 reward、reward hacking。
讀取深度標記:【全文】= 讀 method + appendix(含 PDF 轉文字);【HTML 節錄】= 透過 WebFetch 讀 arXiv HTML,可能只涵蓋前 100k 字元;【摘要/搜尋片段】= 未讀全文,結論把握度低。
所有論文的存在性都由 arXiv / ICML / AAAI 頁面確認(WebFetch 或搜尋結果)。本機無法審查者已註明。

---

## A. 檔頭一:「第一次把 RL / DiffusionNFT / 逐秒 reward 用在音樂」哪些主張已不成立

| 主張 | 狀態 | 證據 |
|---|---|---|
| 「第一次把 RL / 人類偏好 RL 用在音樂生成」 | **不成立** | MusicRL(Cideron et al., arXiv 2402.04229, ICML 2024, PMLR v235 pp. 8968–8984):KL-regularized REINFORCE,MusicLM 加 RM,30 萬筆偏好。【HTML 節錄】 |
| 「第一次把 RL 用在 flow-matching / diffusion 音樂模型」 | **不成立** | MR-FlowDPO(arXiv 2512.10264, Meta, 2025-12)、DiffRhythm+(2507.12890)、DRAGON(2504.15217,對 text-to-music diffusion 用 Diffusion-DPO/KTO 做 20 個 reward)。皆為 DPO 類離線/半線上方法,不是 NFT。 |
| 「第一次把 DiffusionNFT 用在音樂」 | **不成立,且威脅最大** | *Rubric-Based Optimization for Text-to-Music Generation*(Wang et al., arXiv 2610.03589v2, 2026-10-05, UW):**在 ACE-Step v1 上用 DiffusionNFT**,LoRA rank 32、G=4、每次更新 8 prompts、30 s clip、125 updates、AdamW 3e-4、40 步、guidance 1.0(§4.3、附錄 A.5、A.10)。設定與我們幾乎相同。【全文】 |
| 「第一次把 DiffusionNFT 用在 ACE-Step 系 DiT」(含 1.5) | **不成立** | ACE-Step 1.5 技術報告(arXiv 2602.00744v3, 2026-02-06)§4.2 對 DiT 用「DiffusionNTF」(參考文獻寫 DiffusionNFT),reward 為 Attention Alignment Score;細節極少。【HTML 節錄】 |
| 「第一次在 NFT 用 batch 級(pooled)std」 | **做法已有,理論未有** | Rubric 論文 A.5 式 (7):「centered within each prompt group and normalized by the batch-level standard deviation」,A_max = 5,w = clip(A/(2A_max)+1/2, 0, 1);A.10 再次確認「batch-wide standard deviation」。與我們 `w = clamp(0.5 + c/(2·adv_clip))` 同形。但他們沒有 G=4 的 κ=(G−1)/(G−2)、Student-t 或 ν=B(G−1) 的分析。 |
| 「第一次用時間局部的 credit 訓練音訊生成模型」 | **有近似前例(非音樂)** | LoCA(arXiv 2610.28035, 2026-10-20)是 TTS:把句級 reward 重分配到 latent frame,a_it = A_i + δ_it,δ_it = α·M_it·(q_it − q̄_i),Σ_t δ_it = 0(式 5、9)。**這在結構上就是「clip advantage + 去均值的局部項」**。但它是 TTS、自回歸 flow-matching、GROW 損失而非 NFT、局部標籤來自 ASR+forced alignment 而非 RM 逐秒分數、單向去均值(沒有跨樣本去均值)。【HTML 節錄】 |
| 「第一次用逐秒/逐段 RM 分數當訓練 reward」 | **本次搜尋未找到音樂中的等價工作** | 見下方 B 節。MusicRL 把 MuLan 對三段 10 s 取平均、品質/偏好 RM 對前後 20 s 取平均,是「局部評分後聚合」,不是局部 credit。TuneJury 的推論是整段時間平均。 |
| 「第一次發現音樂 RL 的 reward hacking」 | **不成立(一般性)** | MusicRL(品質 RM 單獨訓 ~10k 步使偏好 RM 下降,over-optimization)、TuneJury(reward 與 MAD 漂移,Goodhart)、MR-FlowDPO(EA 當 reward 導致 BPM-std 變差)、GAPT(2511.17879,symbolic 伴奏的 reward hacking)、Rubric 論文(單一評估器優化會劣化其他評估器)。**結尾/響度/靜音這類特定 hack 在本次搜尋中未找到報告**。 |
| 「第一次用 RM 的尾段偏差(tail bias)」 | **本次搜尋未找到等價工作** | 只有 Rubric 論文在限制中說 clip 短,「limiting evaluation of long-range form, transitions, and endings」,且其 rubric 含 "structure and ending"(權重 0.15)與 "terminal silence" 懲罰,但沒有報告尾段偏差。 |

## B. 檔頭二:最接近我們的 5 篇(排名)

1. **Rubric-Based Optimization for Text-to-Music Generation**(arXiv 2610.03589)——同一生成器(ACE-Step v1)、同一演算法(DiffusionNFT)、同樣 G=4、batch 級 std、A_max=5 的 w 映射;只缺逐秒 credit。
2. **LoCA: Local Credit Assignment for RL of Autoregressive Flow-Matching TTS**(arXiv 2610.28035)——a_it = A_i + 去均值局部項,Σδ=0;最接近「保 clip 優勢的時間局部 credit」的數學形式。
3. **ACE-Step 1.5**(arXiv 2602.00744)——同系列模型上的 DiffusionNFT(frame 級注意力對齊 reward,但細節缺)。
4. **MusicRL**(arXiv 2402.04229)——音樂 RL 的奠基與 reward over-optimization 證據;reward 為分段聚合。
5. **TuneJury**(arXiv 2606.17006)——開放音樂偏好 RM,與我們的 proxy-RM 偏差問題、Goodhart 漂移直接相關;另有 companion 論文 2606.21670。

## C. 檔頭三:我們的主張,已被做過 / 本次搜尋未找到等價工作

**已被做過(需在論文中降級為「已知做法」或加引用):**
- 在 ACE-Step v1 + LoRA 上以 DiffusionNFT 做 clip 級 RL(Rubric 論文,2026-10)。
- NFT 的 batch 級 std 正規化 + A_max 截斷 + 線性映射到 [0,1] 的 w。
- 「保持 clip 平均不變的去均值局部項」作為 credit 分解的概念(LoCA,TTS,單向去均值)。
- 音樂 RL 中的 RM over-optimization / Goodhart 漂移(一般層級)。
- 評估用與訓練 reward 不同的評估器(Rubric 論文以 CLAP/SongEval/Audiobox 評估,而 reward 為 ALM rubric)。

**本次搜尋未找到等價工作(不等於沒有人做過):**
- 對 G×T reward 矩陣做雙向去均值(two-way ANOVA 交互作用項)作為 NFT 的時間 credit。
- 由 RM 逐秒(重疊 5 s 窗)分數得到的音樂時間 credit。
- K1(E[ĝ_λ] = (1−λ)μ₀ + λD)、K1-c(不可辨識性)、K2、M1 這類關於局部 credit 強度 λ 的理論。
- G=4 時 κ=(G−1)/(G−2) 的 std 膨脹與 Student-t(3 dof) 分析;ν=B(G−1) 的 pooled 版本。
- reward 空間平衡 vs 參數梯度平衡(Δg = KΔw)的分析。
- 音樂 RM 結尾(tail)偏差與 `local_only` 尾段降權。
- 雙時間 c(i,k,τ) = a_i + λ(τ)ℓ_{i,k}(先前紀錄提到 ReCAST 的 time 指 denoising timestep,本次未重查)。

**最大威脅:** Rubric 論文已公開 ACE-Step v1 + DiffusionNFT + G=4 + 30 s 的幾乎同一基線。基線不能再宣稱新穎;貢獻必須明確定位在「時間局部 credit 的結構與理論」,且該論文是 under review 的 preprint,應以其作為最直接的對照基線。LoCA 則威脅「去均值局部項」概念的原創性,需明確區分(RM 逐秒分數 vs ASR 標籤;雙向 vs 單向去均值;NFT vs GROW;音樂 vs TTS)。

---

## D. 逐篇總表

| # | 論文 | arXiv / 年 | 狀態 | 讀取 | (1) 時間局部 reward/credit 訓練? | (2) 演算法與正規化 | (3) reward hacking | (4) 獨立評估 | 與我們關係 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Rubric-Based Optimization for T2M (Wang) | 2610.03589v2, 2026-10 | preprint, under review | 全文 | 否:clip 級 reward | DiffusionNFT;組內去均值、**batch 級 std**、A_max=5 | 一般性 over-opt(單評估器劣化他者),無尾段/響度 | 是(CLAP/SongEval/Audiobox,非訓練 reward)+ 40 caption 聽測;屬性任務用同一量測 | 相近但有重要差異(基線相同,缺時間 credit) |
| 2 | LoCA (Liu et al.) | 2610.28035v1, 2026-10 | preprint | HTML 節錄 | **是**(TTS,frame 級,ASR 錯誤定位) | GROW 回歸損失;兩個 reward 分別組內 z-score 後 A=z_c+0.5z_s | 未分析 | 部分(ASR 不同模型;speaker 模型不明) | 相近但有重要差異(去均值結構相似) |
| 3 | ACE-Step 1.5 | 2602.00744v3, 2026-02 | tech report | HTML 節錄 | AAS 為 frame 級注意力統計,但未說明如何成 credit | DiffusionNTF(=NFT);細節缺 | 未分析 | 否(自家 reward 模型當指標) | 已有理論/做法,細節不足無法比對 |
| 4 | MusicRL (Cideron) | 2402.04229, 2024 | ICML 2024 | HTML 節錄 | 否:分段取平均成序列 reward | KL-REINFORCE + 學習 baseline | 是:品質 RM over-opt 降低偏好 RM,偏好 RM 降低 MuLan | 人評(經挑選 rater),無程式碼 | 無關(演算法),但為先驅 |
| 5 | TuneJury (Kim) | 2606.17006v1, 2026-06 | preprint | HTML 節錄(前 100k) | 否:推論時間平均;附錄 B 有逐段探針,未讀到 | expert iteration(top decile SFT);DITTO | 是:reward↑ 伴 MAD 漂移,多輪 reward 崩 | CMI-RewardBench + 作者自評 | 已有理論(proxy RM 與 Goodhart),未應用到時間 credit |
| 6 | Improving T2M with Human Preference Rewards (Kim) | 2606.21670, 2026-06 | ICME'26 ATTM 挑戰報告 | 只讀到摘要 | 否 | expert iteration + CRPO | 未見 | 挑戰指標 | 無關 |
| 7 | MR-FlowDPO (Ziv) | 2512.10264v2, 2025-12 | preprint | HTML 節錄 | 否(語意一致性 reward 為逐幀 log-prob 取平均) | flow-matching Diffusion-DPO,β=2000,MRSD 配對 | 是:EA 當 reward → 過度優化音質、BPM-std 惡化;FAD 大幅上升 | 部分(Aes/EA/CLAP 同為訓練 reward);人評 | 無關(DPO),問題相關 |
| 8 | DiffRhythm+ (Chen) | 2507.12890v2, 2025-07 | preprint | HTML 節錄 | 否 | Diffusion-DPO,β=2000;SongEval/Audiobox 配對 | 未明說,提到 Audiobox 可能高估 | 人評 MOS(30 人);自動指標與訓練重疊 | 無關 |
| 9 | DRAGON (Bai) | 2504.15217v2, 2025-04/11 | preprint(頁面未顯示 venue) | HTML 節錄 | 否:32 s 整段 | 分佈式 reward + Diffusion-DPO/KTO | 部分:aesthetics 預測器過擬合降低人評勝率 | 人評 21 人 | 無關 |
| 10 | Resonate (Li) | 2603.11661v1, 2026-03 | preprint | HTML 節錄 | 否 | Flow-GRPO,G=24,**組內 z-score**,β=0.04 | 推測性提及(a=0.9) | 部分(同家族 Qwen Omni)+ 人評 10 人 | 無關(T2A,SDE) |
| 11 | GRPO for DiT T2A (Gu) | 2603.01565v1, 2026-03 | preprint | HTML 節錄 | 否 | GRPO on TangoFlux;R=CLAP+KL+FAD | 未討論 | 弱(指標=reward) | 無關 |
| 12 | MuseCritic (Zhuang) | 2608.11755v2, 2026-08/10 | preprint | 只讀到摘要 | 疑為整曲 | RM + GRPO(Muse-0.6B) | 未見 | SongEval + Audiobox | 無關,資訊不足 |
| 13 | Hallucination-Free Music (Zhang) | 2508.05011v1, 2025-08 | preprint | HTML 節錄 | 否:自承序列級 reward 稀疏;局部只用於 DPO 配對規則 | DPO / PPO / GRPO(去掉 std 項、top-2/bottom-2) | 未直接討論 | 部分(RM 與評估用同 ASR 管線) | 無關,但是「序列級 reward 稀疏」的旁證 |
| 14 | Guided by the Plan (Wang) | 2601.14304v1, 2026-01 | preprint | HTML 節錄 | 部分:critic 預測部分序列的 CLAP,**不更新生成器** | GAE critic,僅推論用 | 未分析 | 弱 | 無關(TTA,非訓練) |
| 15 | GAPT (reward hacking in live music) | 2511.17879, ICLR 2026 | 已發表(ICLR 2026) | 只讀到搜尋摘要 | 否 | 對抗式後訓練 | 是:RL 降低多樣性、移除規則項顯示 reward hacking | 未讀 | 無關(symbolic) |
| 16 | Tango 2 (Majumder) | 2404.09956, ACM MM 2024 | 已發表 | 只讀到搜尋片段 | 否 | Diffusion-DPO,Audio-alpaca | 未讀 | 未讀 | 無關 |
| 17 | BATON (Liao) | 2402.00744, IJCAI 2024 | 已發表 | 只讀到搜尋片段 | 否 | reward-weighted likelihood + 原損失正則 | 未讀 | 未讀 | 無關 |
| 18 | Music Arena (Kim) | 2507.20900v2, NeurIPS 2025 Creative AI | 已發表 | 只讀到搜尋摘要 | 否(資料集) | — | — | 人類偏好資料 | RM 資料來源 |
| 19 | SongEval (Yao) | 2505.10793, 2025 | preprint/資料集 | 只讀到搜尋摘要 | 整曲評分 | — | — | 16 位專業標註 | 評估器 |
| 20 | MusicEval (Liu) | 2501.10811, ICASSP 2025 | 已發表 | 只讀到搜尋摘要 | clip 級 | — | — | 14 專家 | 評估器 |
| 21 | Meta Audiobox Aesthetics (Tjandra) | 2502.05139, 2025 | preprint | 只讀到搜尋摘要 | clip 級四軸 | — | — | MOS | 常見 RM / 評估器 |
| 22 | Aligning Generative Music AI with Human Preferences (Herremans) | 2511.15038, AAAI 2026 | 已發表 | 只讀到搜尋摘要 | 綜述,提及時間一致性 | — | — | — | 綜述,可用於引用 |
| 23 | ACE-Step v1 (Gong) | 2506.00045, 2025 | preprint | 只讀到搜尋片段 | 否 | — | — | — | 基底模型;據搜尋片段把 RL 列為未來工作 |
| 24 | SongBloom (Yang) | 2506.07634, NeurIPS 2025 | 已發表 | 只讀到搜尋片段 | 否 | 套件頁提到有 DPO 後訓練檢查點(2025-09);論文內容未查證 | 未讀 | 未讀 | 無關 |

未能確認的起始清單項目:
- **MusicGo**:搜尋只找到商業產品(網頁/iOS 應用),**查無對應的學術論文**。
- **YuE** 的 RL/DPO 階段:只在 DiffRhythm 系論文中作為基線出現,未查到其自身的 RL 階段,**查無**。
- **CLAP-based reward**:作為 reward 出現在 MR-FlowDPO、Resonate、GRPO-DiT-T2A 與 TuneJury 的編碼器;無單獨論文。
- **MusicPrefs**:僅經由 TuneJury 的資料組成(2,515 對)確認為偏好資料集,原論文未另行查證。

---

## E. 重點論文詳述

### E1. Rubric-Based Optimization for Text-to-Music Generation【全文,含 PDF 轉文字】
- 1–3. Ping Wang et al.(UW;Koh、Smith),arXiv:2610.03589v2,cs.SD,2026-10-05。狀態:PDF 標示「Preprint. Under review.」
- 4. 數學。
  - 式 (1):R_rubric = Σ w_k s_k / Σ w_k,ALM 逐維度評分;DiffusionNFT 時各維度先除以 10,使 reward 落在 [0,1]。
  - 附錄 A.5 式 (6)-(8):r_i = R_rubric;A_i = (r_i − r̄)/(σ_batch + ε),截斷到 [−A_max, A_max],A_max = 5;ρ_i = clip(A_i/(2A_max) + 1/2, 0, 1)。
  - L_NFT = E[A_max ρ_i·ℓ⁺ + (1−ρ_i)·ℓ⁻] + β_KL·E‖v − v_ref‖²,β_KL = 1e-3。其中 v⁺ = v、v⁻ = 2v_old − v(即 β=1 的混合係數),ℓ^± = ‖x_t − t v^± − x_0‖²/(平均絕對重建誤差,stop-grad)。v_old 以 d = min(1e-3·step, 0.5) 更新。
  - 與我們 brief 的差異:我們的 v⁺ = βv + (1−β)sg(v_o),此處 β=1;逐 frame 損失與 w 為每 clip 純量。注意 L_NFT 式中前導項寫作 "A_max ρ_i" 的縮放。
- 5. 程式碼:頁面未提供(「未找到」)。
- 6. 關係:**相近但有重要差異**。同基線,reward 為 clip 級、無時間 credit、無雙向去均值。
- 7. 已解決:ALM rubric reward 可在 ACE-Step 上以 DiffusionNFT 取得較 DPO 大得多的 CLAP/SongEval/Audiobox 同時提升;單評估器 DPO 會劣化其他評估器;Music Flamingo 在 joint prompting 下維度分數塌縮。
- 8. 未證明:跨生成器泛化;長曲結構;任何時間局部 credit。
- 9. 限制:clip 短,結尾/轉場評估受限;只用開源 ALM;40 caption 聽測的 95% 區間 48–89%。
- (1) 否。(2) NFT,batch std。(3) 無特定 hack,但描述單評估器過度優化。(4) 是(獨立評估器 + 聽測);但屬性任務(tempo/key/instrument)以訓練 reward 同一量測評估,論文自稱 oracle 風格。

### E2. LoCA【HTML 節錄】
- 1–3. arXiv:2610.28035v1,cs.SD,2026-10-20;通訊作者 Jie Liu 等;基底 VoxCPM2(2B,自回歸 flow-matching TTS)。preprint。
- 4. 數學:
  - 式 (1):A_i = z_c + 0.5·z_s(兩 reward 各自組內正規化後合併)。
  - 式 (5):q̄_i = Σ_t M_it q_it / max(1, Σ_t M_it);δ_it = α·M_it·(q_it − q̄_i),α = 0.2;a_it = A_i + δ_it。
  - 式 (9):Σ_t δ_it = 0。
  - 式 (4):GROW,L = (1/N)Σ(A_i E_it + β D_it),β = 0.025;式 (6)-(7):雙邊閾值回歸 L = (1/N)Σ([a]₊[E−ℓ]₊ + [−a]₊[u−E]₊ + βD)。
  - 局部標籤 q_it ∈ {−1, 0, 1} 來自 Qwen3-ASR + forced aligner(§3.2)。
- 5. 程式碼:未找到(只引用 GLM-TTS 的輔助程式)。
- 6. 關係:**相近但有重要差異**。差異:(a) TTS;(b) 局部訊號是離散錯誤標籤,不是 RM 逐秒分數;(c) 只對時間去均值(單向),沒有對樣本去均值,因此沒有「每秒對樣本和為 0」性質;(d) 損失是 GROW 閾值回歸,不是 NFT 正/負隱式策略混合;(e) 沒有 λ 的理論、沒有 κ 分析。
- 7. 已解決:在 3,624 項 CV3 上錯誤率 4.758% vs 基底 5.986% vs GROW 5.553%;SIM 升至 69.137。
- 8. 未證明:無理論保證;單 seed、單骨幹。
- 9. 限制:局部標籤繼承 ASR 與時間對齊誤差。
- (1) 是,frame 級;(2) GROW,兩 reward 各自 z-score;(3) 未分析(但有 severe failure rate 指標,含尾端靜音 ≥1.2 s、內部靜音 ≥1.5 s);(4) 部分獨立(訓練 ASR 與評估 ASR 不同)。
- **注意**:LoCA 的 severe-failure 指標把「尾端靜音」列入失敗,這是尾段問題在語音域已被注意到的旁證,但不是 RM 尾段偏差。

### E3. ACE-Step 1.5【HTML 節錄,§4.2 簡短】
- 1–3. arXiv:2602.00744v3,2026-02-06,技術報告;權重 MIT 授權。
- 4. §4.2:DiT 用 DiffusionNTF,reward 為 Attention Alignment Score(coverage、monotonicity、path confidence,以 DTW 對齊 token-to-frame 與 frame-to-token 注意力);LM 用 GRPO + PMI reward(風格 50%、歌詞 30%、metadata 20%)。報告**無編號式**,未說明 AAS 是逐 frame 還是整序列,未給 G、正規化或時間 credit。
- 5. 程式碼:官方頁面 https://ace-step.github.io/ace-step-v1.5.github.io/(文中未給獨立 repo)。
- 6. 關係:**已有理論/做法,細節不足無法比對**。
- 9. Table 1 的設定為「無 RL」,因此 RL 效果未被單獨量測;評估指標與訓練 reward 相近,非獨立。
- (1) 不明;(2) NFT,細節缺;(3) 未分析;(4) 否。

### E4. MusicRL【HTML 節錄】
- 1–3. arXiv:2402.04229(2024-02-06),ICML 2024,PMLR 235:8968–8984。
- 4. KL-regularized REINFORCE,學習值函數 baseline,KL 到初始 MusicLM。品質分(預測 MOS 1–5)縮放到 [0,1] 與 MuLan 結合。
- 時間處理:MuLan 對 30 s clip 的三段 10 s 取平均;品質/偏好 RM 對前 20 s 與後 20 s 取平均。這是「局部評分後聚合為序列 reward」。
- 5. 程式碼:無。
- (3) 品質 reward 單獨訓練約 10k 步會降低偏好 RM 分數;過度優化偏好 RM 會降低 MuLan。KL 當漂移代理。
- (4) 人評 101 prompts,rater 經挑選;自述 rater 與一般使用者的母體落差。
- 6. 無關(演算法層級)。

### E5. TuneJury【HTML 節錄,未讀完附錄】
- 1–3. arXiv:2606.17006v1,2026-06-15,preprint。作者 Kim, Lee, Xia, Ma, Koo, Saito, Mitsufuji, Donahue。
- 4. RM:LAION-CLAP audio/text + MERT-v1-330M 凍結編碼器,2.8M 參數 MLP,RankNet 成對 logistic 損失;約 17.5K 對(Music Arena 699、MusicPrefs 2,515、AIME 15,600、SongEval 2,986)。保留測試 0.7086 準確度。
- 後訓練:FluxAudio-S(~120M)上 offline expert iteration(top decile SFT);lr 1e-6 → 5e-6 → 1e-5,勝率 67 → 73 → 75/100;多輪 reward 逐輪崩。DITTO 在 SAO-small 上 reward 升、MAD 升。
- 時間處理:主文稱推論為時間平均;附錄 B 有逐段/時間結構探針,**內容未讀到**。
- 5. 程式碼:https://github.com/yonghyunk1m/TuneJury。
- (3) 有:reward-fidelity trade-off,Goodhart。
- (4) 外部基準 CMI-RewardBench,但由作者自跑。
- 6. 已有理論(代理 RM 偏差),未應用到時間 credit。與我們的「RM 尾段偏差」問題相關,值得補讀附錄 B。

### E6. 其他重點
- **MR-FlowDPO**:semantic consistency reward 以 HuBERT 第 12 層 k-means 的逐幀 log-prob 取平均得全域分數(式 3–4),並設最大閾值,因高值與靜音/噪音相關。這是**靜音可被 reward 利用**的間接證據,值得引用。FAD 由 2.70 升到 6.47(400M)與 4.96 升到 11.26(1B),CLAP 微降。
- **DRAGON**:per-song FAD 把波形切塊建立嵌入分佈,但不是時間 reward。
- **Resonate**:Flow-GRPO,組內 std 正規化,G=24;reward 為整段 "Yes/No" 機率。
- **Hallucination-Free Music**:作者自承單一序列 reward 稀疏;GRPO 去掉 std 項,僅用 top-2/bottom-2。可旁證「G 小時 std 不穩」的實務處理,但未做理論。

---

## F. 對我們研究問題的整體判斷(保守)

1. 基線新穎性:已被 Rubric 論文(2026-10)佔去。投稿應把它列為最接近基線並盡量復現其設定。
2. 時間 credit 概念:LoCA 在 TTS 做了結構相近的 mean-preserving 局部項。我們的差異必須明寫成:RM 逐秒重疊窗分數、雙向去均值(ANOVA 交互作用)、NFT 損失、盒形約束投影、理論(K1、K1-c、K2、M1、R1/P1)。
3. 在本次搜尋中,**沒有**找到任何音樂(或一般音訊)工作報告「尾段/結尾的 RM 偏差」或「局部 credit 放大尾段 exploitation」。這支持我們的 Phase IV 問題 2 的新穎性,但只限於「本次搜尋未找到」。
4. 評估獨立性是審稿人常問項:Rubric 論文做到了(獨立評估器 + 聽測),MR-FlowDPO、DiffRhythm+、GRPO-DiT-T2A 沒有做到。我們的設計(獨立評估 + held-out)應明確強調。
5. 未讀全文或證據薄弱處:TuneJury 附錄 B、MuseCritic、Tango 2、BATON、GAPT、Music Arena、SongEval、MusicEval、Audiobox、SongBloom DPO、ACE-Step v1。這些的結論只到摘要/片段層級。

## G. 搜尋查詢與日期(皆 2026-12-14;僅用論文標題與技術名詞)

1. MusicRL aligning music generation to human preferences Cideron
2. Rubric-Based Optimization for Text-to-Music Generation
3. TuneJury music preference arXiv
4. LoCA local credit assignment audio generation reward
5. DRAGON distributional rewards optimize diffusion generative models audio music
6. MusicGo music generation reinforcement learning preference
7. DiffRhythm+ OR SongBloom OR YuE preference optimization DPO song generation
8. ACE-Step 1.5 reinforcement learning reward music generation foundation model
9. GRPO OR DiffusionNFT OR Flow-GRPO text-to-audio music generation reward 2026 arXiv
10. Music Arena live evaluation text-to-music preference dataset arXiv
11. music generation reward model segment-level OR frame-level OR time-aware reward credit assignment diffusion reinforcement learning
12. reward hacking music generation reward model exploitation loudness ending silence
13. SongEval benchmark aesthetic evaluation full-length songs arXiv
14. Meta Audiobox Aesthetics unified automatic quality assessment speech music sound
15. Tango 2 aligning diffusion-based text-to-audio generations through direct preference optimization; BATON aligning text-to-audio human preferences
16. Aligning Generative Music AI with Human Preferences: Methods and Challenges
17. SongBloom coherent song generation interleaved autoregressive sketching diffusion refinement DPO
18. MusicEval generative music dataset automatic evaluation MOS arXiv
19. BATON: Aligning Text-to-Audio Model with Human Preference Feedback arXiv
20. "MusicGo" music generation
21. 直接讀取:arXiv 2610.03589(HTML 與 PDF)、2610.28035、2512.10264、2606.17006、2606.21670、2602.00744(兩次)、2603.11661、2603.01565、2504.15217v2、2608.11755、2601.14304、2507.12890v2、2402.04229、2508.05011、2611.25530

限制:搜尋引擎僅限美國;多數 2026 年論文超出常見知識範圍,存在性依 WebFetch 回傳的頁面確認;WebFetch 的摘要由小模型產生,對「未讀全文」之項目已降級標示。Rubric 論文的 A.5/A.10 內容另以 PDF 轉文字直接核對原文。
