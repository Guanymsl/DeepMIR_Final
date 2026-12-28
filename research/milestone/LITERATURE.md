# Part V:文獻與貢獻定位(Literature & Contribution Positioning)

> **狀態:** 2026-12-15,公開版。
>
> **查證方式:** 第 8 節每一筆引用的標題、作者與年份,都在 2026-12-15 重新核對過。來源依序是 arXiv API、Crossref、DataCite,以及 PMLR、JMLR、NeurIPS 等官方頁面。
> - venue 只在 arXiv 註記、官方頁面或 Semantic Scholar 紀錄有明確證據時才寫。三者都沒有的,只寫 arXiv 編號。
> - 內容層級的敘述都標了閱讀深度(見 §0.2)。
>
> **用語:** 「在我們搜尋範圍內未見」只代表在 §9 列出的檢索中沒有找到,**不代表沒有人做過**。本文不主張任何「首次」。

---

## 0. 結論先行

### 0.1 七點摘要

1. **基線不新。** 在 ACE-Step 上用 LoRA 跑 DiffusionNFT,已有前作:
   - Wang et al.(2026,Rubric-Based Optimization)在 ACE-Step v1 上做過;
   - ACE-Step 1.5 技術報告自己的 RL 階段也用了 DiffusionNFT。
2. **逐位置(時間/空間)credit 不新。**
   - 影片:LongCat-Video-Avatar 1.5。影像空間:SpatialFlow-GRPO、SCANNER。TTS:LoCA。LLM agent:When Fine-Grained Credit Helps and Hurts。這些都已有逐位置 advantage。
   - **音樂上,MORPH(Meng 2026,Zenodo 預印本)已在 flow matching 上做了「flow time × 樂段」的雙軸 credit。**
   - A6 的式子在代數上屬於「整段 advantage + 逐位置組內 advantage」的凸組合族(§3.4)。
3. **細粒度 credit 會利用有偏 reward,這在 LLM agent 上已有經驗前例**(Zhao et al. 2026:固定 λ 會被 process reward 利用,λ 衰減可以緩解)。我們能主張的是音樂擴散上的具體機制鏈與量測,不是這個現象本身。
4. **時間信任域的零件全部是借來的:**
   - Lagrangian dual、PID 控制、p-norm(冪平均)約束聚合、CVaR;
   - 逐 token 加權 KL;
   - max 與平均 KL 的 trust region。

   可能新的只有兩點:聚合方式是峰值敏感的,對象是「輸出時間位置上的 reference 偏離」。MORPH 已有「樂段 KL + dual 預算」,但用的是均勻聚合。
5. **全域 dual 控制器 × AdamW 凍結:每個元件都是已知的。**
   - Lagrangian 的過衝與振盪:Stooke et al. 2020、Sohrabi et al. 2024。
   - Adam 的 β₂ 指數記憶:Kingma & Ba 2015。
   - v 與當下 g² 脫鉤:Bai et al. 2026。

   在我們搜尋範圍內,未見有人把「dual 過衝 → primal 二階動差灌大 → 策略凍結」這條鏈連起來報告。
6. **評估面有兩個風險:**
   - 小樣本下的 FAD 不可靠。
   - 我們的 RM 用凍結的 MERT 特徵,所以 FD-MERT 不是獨立證據。
7. **最大的三個定位風險**(詳見 §7.3):
   - MORPH;
   - Rubric-T2M 與 RLinf 的逐 frame NFT 實作;
   - When-FG,加上凸組合 credit 族與逐位置 KL 文獻。

> **對本報告其他章節的更正建議。** 若其他章節寫到「音樂生成目前沒有對應的 temporal credit 做法(在我們的搜尋範圍內)」,應改為:**音樂上已有 MORPH 的樂段層級 credit(counterfactual 分支,非 NFT),以及 LoCA 在 TTS 上的 frame 層級 credit;我們的差異在逐秒 RM 分數、NFT 損失與雙向置中。**

### 0.2 閱讀深度標記

| 標記 | 意義 |
|---|---|
| (摘) | 2026-12-15 讀了摘要或官方頁面 |
| (部) | 內容取自先前的部分全文閱讀紀錄(arXiv HTML 或 PDF 轉文字),本次只重新核對書目。式號、章節號可能有誤,正式投稿前要回原文核對 |
| (書) | 只核對書目,作為標準工具引用 |

---

## 1. Diffusion / flow-matching 強化學習

### 1.1 Reverse-process policy gradient

**DDPO**(Black et al. 2024)(部)
- 把去噪過程寫成多步 MDP,用 REINFORCE 或 PPO 式 clipping 更新,reward 是整張影像的純量。
- 原文不加 KL,靠 clipping 與挑選 checkpoint 控制漂移。

**DPOK**(Fan et al. 2023)(部)
- 在同類梯度上加逐去噪步的 KL 正則,並用「輸出 KL ≤ 各步 KL 總和」的上界作為依據。
- Zhang et al.(2024)把這類方法擴展到大規模、多 reward 的設定。

**Flow-GRPO**(Liu et al. 2025)(部)
- 把 flow matching 的 ODE 改成等邊際的 SDE,再套 GRPO。
- 逐步 KL 有閉式解,正比於 ‖v_θ − v_ref‖²。
- 作者報告 KL 能抑制 reward hacking。

**其他 GRPO 系變體:**
- DanceGRPO(Xue et al. 2025)(部):預設不加 KL。
- MixGRPO(Li et al. 2025)、BranchGRPO(Li et al. 2025)(書):改善 SDE/ODE 混合取樣與分支效率。
- TempFlow-GRPO(He et al. 2026)(部):依噪聲大小給每個去噪步加權,並用軌跡分支定位 credit。
- GRPO-Guard(Wang et al. 2025)(摘):用 ratio 正規化處理 flow matching 中的隱性過度最佳化。

### 1.2 直接反傳與隨機最優控制

- **直接反傳可微 reward:** ReFL / ImageReward(Xu et al. 2023)、DRaFT(Clark et al. 2024)、AlignProp(Prabhudesai et al. 2023)(部)。依先前閱讀,DRaFT 報告了 reward hacking 造成的多樣性崩塌,AWM 的相關工作段落也指出這類一階方法較易 reward hack。我們的 RM 雖可微,但本專案不採用這條路線。
- **把 KL 正則微調寫成熵正則控制:** Uehara et al.(2024)(摘);Adjoint Matching(Domingo-Enrich et al. 2025)(部)。後者指出 KL 正則微調需要 memoryless noise schedule。

### 1.3 離線與偏好式

- Diffusion-DPO(Wallace et al. 2024)、D3PO(Yang et al. 2024)、Diffusion-KTO(Li et al. 2024)把 DPO(Rafailov et al. 2023)搬到擴散模型(書)。
- 這三者都是離線或半線上的成對偏好,不使用逐位置 reward。

### 1.4 Forward-process 系(DiffusionNFT 一族)

**DiffusionNFT**(Zheng et al. 2026)(部)
- 不需要 likelihood:用乾淨樣本做 forward noising,以隱式的正、負策略 v⁺ / v⁻ 混合構成損失,可直接用原本的 ODE 取樣器。
- 論文本身**沒有** KL 或 reference 項,只用 EMA 的 old policy。
- 依先前對官方程式碼的閱讀紀錄,實作中另有選用的 velocity-MSE reference 項。本次未重新核對程式碼。
- 本專案的 A3 就是這個方法。

**同族與相關的分析:**
- AWM(Xue et al. 2026)(部):以 advantage 加權的 flow-matching 損失。
- Unified Path-Space(Xu et al. 2026)(部):把 Flow-GRPO、AWM、NFT 統一成「value-gradient 估計 + 時間權重」,並主張彼此的效率差主要來自變異數。
- DiffusionART(Wan et al. 2026)(部):把 NFT 的力分解成 guidance、consistency、restoration 三項,並以「先聚合再傾斜」從構造上去掉 consistency 項。
- AGA(Cao et al. 2026)(部):分析 anchor coupling,並報告 NFT 類方法的 reward 過度最佳化。
- CRD(Zhu et al. 2026)(部):以置中的 reward 殘差抵消 prompt 層級常數,並使用依 reward 自適應的 velocity-MSE reference 項。
- ORW-CFM-W2(Fan et al. 2025)(部):以「W₂² ≤ 速度場 MSE 積分」的上界作為 velocity-MSE 正則的理由。
- ADRPO(Fan et al. 2025)(摘):依每個樣本的 advantage 調整散度強度。

### 1.5 擴散 RL 中的 trust region 與 KL:沿什麼維度拆、怎麼聚合

| 方法 | reference / trust-region 項 | 沿什麼拆 | 聚合與係數 | 深度 |
|---|---|---|---|---|
| DDPO | PPO clipping,沒有 KL | — | — | 部 |
| DPOK | 逐去噪步 KL | 去噪步 | 等權加總,固定 β | 部 |
| Flow-GRPO | 逐步 KL ∝ ‖v_θ − v_ref‖² | 去噪步 | 均勻平均,固定 β | 部 |
| DanceGRPO | 預設不用 KL | — | — | 部 |
| DiffusionNFT | 論文:EMA old policy(隱式 trust region) | — | — | 部 |
| Rubric-T2M 的 NFT | velocity MSE 對 reference | — | 全域平均,係數 1e-3 | 部 |
| ORW-CFM-W2 | velocity MSE(W₂ 上界) | 均勻 t | 全域平均,固定 | 部 |
| ADRPO | W₂ 或 KL | 樣本 | 依 advantage 自適應 | 摘 |
| CRD | λ(t) 加權的 velocity MSE | 去噪步 | 依 reward 自適應 | 部 |
| TDPO-R(Zhang et al. 2024) | 逐步 temporal critic + neuron reset | 去噪步 | — | 摘 |
| VideoAlign / Flow-DPO(Liu et al. 2025) | 隨 timestep 變的 β_t | 去噪步 | 作者回報非均勻 β_t 導致 hacking,最後改回常數 | 部 |
| GRPO-Guard | ratio 正規化 | 去噪步 | — | 摘 |
| NormGuard(Pan et al. 2026) | 只在 velocity norm 超過 reference 時才罰(hinge) | — | — | 摘 |
| DFR(Passaro et al. 2026) | 分布層級正則;批評速度場 ℓ₂ 只間接約束取樣分布 | — | — | 摘 |
| GARDO(He et al. 2025) | 不確定性閘控的正則 + 定期更新 reference | 樣本 | 閘控 | 摘 |
| DiffusionART | trust-region mask | 狀態 | 閾值 | 部 |
| Focus-N-Fix(Xing et al. 2025) | 遮罩外的輸出要與預訓練模型一致 | **輸出空間位置**(二值遮罩) | 固定 β | 部 |
| MORPH(Meng 2026) | 逐樂段、依維度正規化的 Gaussian KL + dual 預算 | **輸出音樂時間**(樂段) | **均勻**聚合,線性 dual 更新 | 部 |

**小結:**
- 擴散 RL 的 KL / reference 正則幾乎都沿去噪時間 τ 或沿樣本拆分。
- 沿**輸出位置**拆的,我們只找到兩個:Focus-N-Fix(空間、二值遮罩)與 MORPH(樂段、均勻預算)。
- 本專案的「參考偏離」D_t 是速度場 MSE,**不能直接稱為 KL**。Flow-GRPO、ORW-CFM-W2、DFR 都討論過速度場 MSE 與分布散度之間的距離。

---

## 2. 音樂與音訊生成的 RL 與偏好對齊

### 2.1 訓練期對齊

**MusicRL**(Cideron et al. 2024)(部)
- 在 MusicLM 上做 KL 正則的 REINFORCE,使用約 30 萬筆使用者成對偏好訓練的 RM。
- 作者回報 over-optimization:單獨最佳化品質 RM 會降低偏好 RM 的分數。
- reward 是分段評分後的聚合,**不是**時間局部 credit。

**DPO 類:**
- MR-FlowDPO(Ziv et al. 2025)(摘 + 部):用多個自動 reward 建構偏好對,做 flow-matching DPO。依先前閱讀,作者觀察到某些 reward 與靜音、噪音相關,因此設了閾值。
- DRAGON(Bai et al. 2025)(摘):分布式 reward,以 Diffusion-KTO / DPO 最佳化。
- DiffRhythm+(Chen et al. 2025)(書):整首歌曲生成的 DPO。
- Zhang et al.(2025)(部):歌詞與人聲幻覺的偏好最佳化;作者自承序列層級 reward 稀疏。

**Rubric-Based Optimization**(Wang et al. 2026)(摘 + 部)
- 用 audio-language model 依 rubric 評分。在 MusicGen-small 與 ACE-Step v1 上做 DPO,並在 ACE-Step v1 上直接以分數做 DiffusionNFT。
- 摘要明說:只用單一自動評估器建構偏好時,被最佳化的評估器上升,其他獨立評估器下降。
- 依先前閱讀,其 NFT 設定是 G = 4、batch 層級 std、velocity-MSE reference 係數 1e-3,與本專案非常接近。

**ACE-Step 1.5**(Gong et al. 2026)(摘 + 部)
- 摘要稱其對齊「只依賴模型內部機制的 intrinsic RL」。
- 依先前閱讀,DiT 端用 DiffusionNFT,reward 是注意力對齊分數。細節很少,未說明是否有時間 credit。

**TuneJury 與相關工作:**
- TuneJury(Kim et al. 2026)(摘 + 部):公開的成對 RM。依先前閱讀,特徵是凍結的 CLAP 加 MERT;後訓練時觀察到 reward 與 fidelity 的取捨(Goodhart)。
- Kim et al.(2026b)把它用於 ICME 2026 TTM 挑戰的後訓練(書)。
- GAPT(Wu et al. 2026)(書):符號音樂互動中的 reward hacking 與對抗式後訓練。

**MusicGen 的 RLHF:** 在我們搜尋範圍內未找到專門論文。最接近的是 Rubric-T2M 在 MusicGen-small 上做的 DPO。

### 2.2 推論期最佳化(不更新權重)

- DITTO(Novack et al. 2024)與 DITTO-2(Novack et al. 2024b)(摘):對初始噪聲 latent 做梯度最佳化,可用任何可微損失。
- Reward-guided iterative refinement(Uehara et al. 2025)與 LiDAR(Kim et al. 2026)(摘):以 reward 引導取樣。
- 這些方法與本專案「固定推論流程、只研究 RL 更新」的設計正交,但可作為「同一 RM 在推論期能被利用到什麼程度」的對照。

### 2.3 Text-to-audio

- Tango 2(Majumder et al. 2024):Diffusion-DPO。BATON(Liao et al. 2024):人類回饋加權似然。兩者都只核對書目(書)。
- Resonate(Li et al. 2026):以 large audio-language model 的線上回饋做 Flow-GRPO。Gu et al.(2026):在 DiT 式 T2A 上做 GRPO。兩者都讀了摘要(摘)。
- 以上都沒有時間局部 credit。

### 2.4 音樂 reward model 與偏好資料

**偏好資料與基準:**
- MusicPrefs 與 MAD 指標(Huang et al. 2025);
- Music Arena(Kim et al. 2025);
- AIME 基準(Grötschla et al. 2025;我們 RM 的訓練標籤來源);
- SongEval(Yao et al. 2025)、MusicEval(Liu et al. 2025)。

**RM:**
- MusicRL 的使用者偏好 RM;
- TuneJury;
- MuseCritic(Zhuang et al. 2026)(摘):以自然語言美學評論學出多面向 RM;
- DRAGON 的美學預測器。

**共同限制:**
- 這些 RM 幾乎都以整段標籤訓練。
- 推論時的時間處理多半是取平均。
- **在我們搜尋範圍內,沒有一篇驗證過 RM 的逐秒輸出能定位局部品質。**

### 2.5 與本專案的關係

| 本專案元素 | 最接近的前作 | 狀態 |
|---|---|---|
| ACE-Step + LoRA + DiffusionNFT(A3) | Rubric-T2M(ACE-Step v1);ACE-Step 1.5 的 RL 階段 | **已有** |
| 音樂 RL 的 over-optimization / Goodhart | MusicRL、TuneJury、MR-FlowDPO、Rubric-T2M | **已有(一般層級)** |
| 用與訓練 reward 不同的評估器驗收 | Rubric-T2M | **已有** |
| RM 逐秒分數當訓練 credit | 音樂:MORPH 用樂段 counterfactual credit。TTS:LoCA 用 ASR 對齊的 frame credit | 在我們搜尋範圍內未見「RM 逐秒分數 + NFT」的組合 |
| 音樂 RM 對自然淡出的系統性懲罰 | 旁證:LoCA 把尾端靜音列為失敗;MR-FlowDPO 的靜音相關閾值;Rubric 有 terminal-silence 項 | 在我們搜尋範圍內未見直接報告 |

---

## 3. Dense / temporal reward 與 credit assignment

### 3.1 LLM 與一般 RL

**經典 credit assignment:**
- baseline 與 control variate:Williams 1992、Weaver & Tao 2001、Greensmith et al. 2004;Tucker et al.(2018)提醒這類 baseline 的變異數收益常被高估。
- GAE(Schulman et al. 2016)、RUDDER(Arjona-Medina et al. 2019)、HCA(Harutyunyan et al. 2019)、CCA(Mesnard et al. 2021);綜述見 Pignatelli et al.(2023)(書)。

**Token、段落與步驟層級的 reward:**
- Fine-Grained RLHF(Wu et al. 2023):多個 RM 給出逐段 dense reward。
- RTO(Zhong et al. 2025):token-wise reward 的樣本複雜度優勢。
- ABC(Chan et al. 2024):用 RM attention 重分配,並保持最優策略。
- Segment-level reward(Yin et al. 2025)(部)。
- TDPO(Zeng et al. 2024)(書)。

**Process reward model:**
- 結果式與過程式監督的比較:Uesato et al. 2022。
- PRM 與逐步驗證:Lightman et al. 2024、Math-Shepherd(Wang et al. 2024)。
- 隱式 PRM:PRIME(Cui et al. 2025)(書)。
- PURE(Cheng et al. 2025)(部):sum-form credit 的誤差隨 horizon 放大,改用 min-form。

**Group-relative 正規化:**
- GRPO(Shao et al. 2024)、RLOO(Ahmadian et al. 2024)(書)。
- Dr. GRPO(Liu et al. 2025)(部):std 正規化會改變 estimand。

**與 A6 最接近的 LLM 工作:**
- **When Fine-Grained Credit Helps and Hurts**(Zhao et al. 2026)(摘 + 部):
  - 式子為 outcome advantage + λ·(逐 turn 組內正規化的 process reward)。
  - 固定 λ 時,process reward 上升、outcome 下降;把 λ 衰減到 0 可以緩解。
- DATC(Hu et al. 2026)(摘):保持整段 advantage 的正負號與平均,依 RM 梯度方向分配 token 權重。
- S2T-RLHF(Chen et al. 2026)(書):質量守恆的分層分配。
- PROGRS(Rezaei et al. 2026)(書):outcome 引導的 process reward。

### 3.2 擴散模型:兩種「時間」必須分開

| 軸 | 代表工作 | 與本專案 |
|---|---|---|
| **去噪時間 τ**(哪一步去噪貢獻了 reward) | Dense reward view(Yang et al. 2024)、TDPO-R、CoCA(Liao et al. 2025)、Stepwise-Flow-GRPO(Savani et al. 2026)、DenseGRPO(Deng et al. 2026)、ReCAST(Chen et al. 2026,建在 DiffusionNFT 上)、OTCA(Li et al. 2026)、TempFlow-GRPO、BranchGRPO | 不同軸。本專案的「秒」是**生成內容自身的時間**,不是 τ |
| **內容空間位置**(影像區域) | SpatialFlow-GRPO(Yang et al. 2026)、SCANNER(Hu et al. 2026)、ImageDoctor(Guo et al. 2025)、ViPO(Ni et al. 2025)、CAST(Yu & Lu 2026)、ReSC-Flow-GRPO(Yang et al. 2026b)、Focus-N-Fix | 同構、不同軸。SpatialFlow-GRPO 與 SCANNER 的「整體 + 逐區域」凸組合與 A6 同族(§3.4) |
| **內容時間**(影片幀、語音幀、音樂段) | 見 §3.3 | 本專案所在的軸 |

**兩個要特別比較的「雙軸」工作:**
- SCANNER(部):全域與區域的混合權重隨去噪噪聲變化,也就是 τ × 空間。
- MORPH(部):flow step × 樂段。

本專案沒有做隨 τ 變化的 credit,但若日後做,必須正面比較這兩篇。

### 3.3 影片與音訊上的內容時間 credit

**影片:**
- LongCat-Video-Avatar 1.5(Meituan LongCat Team 2026)(摘 + 部):影片 diffusion GRPO 的逐時間分段 group-centered advantage。
- DenseDPO(Wu et al. 2025)(部):1 秒片段層級的偏好。
- HALO(Wang et al. 2025):patch 層級 reward。
- TVRL(Wang et al. 2026):逐幀、逐 token 的 credit 與粒度的 bias–variance 論證。

**NFT 上的逐位置權重:**
- OmniNFT(Zhang et al. 2026)(部):逐 token 的 loss 乘數,**不是**逐位置的 r。
- **RLinf**(Yu et al. 2025;程式庫 RLinf/RLinf)(部):依先前讀取的開源程式碼,其 DiffusionNFT 影片管線已有兩點:
  - 逐 frame-chunk 的 group advantage;
  - 映射 (A + c)/(2c) 到逐位置的 NFT optimality probability。

  這與本專案的映射相同,但沒有雙向置中與 λ。這部分只見於程式碼,沒有論文化。
- π-StepNFT(Wang et al. 2026):NFT + 逐環境步的 advantage(序列決策,不是單一樣本內的時間)。

**語音:**
- LoCA(Liu et al. 2026)(摘 + 部):用 ASR 對齊定位內容錯誤,把句級 advantage 重分配到 acoustic frame,形式為 a_it = A_i + δ_it,Σ_t δ_it = 0。
- FPO(Yao et al. 2025)(書):只在出問題的語音片段計算偏好損失。

**音樂:**
- **MORPH**(Meng 2026,Zenodo,單一作者、未經同儕審查、未列程式碼)(摘 + 部):
  - credit 沿 flow time 與樂段兩軸分配;
  - 以 counterfactual 分支重抽單一樂段;
  - leave-one-out baseline,尺度只用先前批次計算;
  - 有 reference KL 預算;
  - 2×2 factorial 顯示兩軸有正交互作用。

### 3.4 A6 在這個文獻族中的位置:哪些是借來的

記第 g 首、第 k 秒的 reward 為 r_{gk}。定義:
- m_k:第 k 秒的組內平均;
- m:總平均;
- R_g:第 g 首的整段平均;
- σ:整段分數的組內 std。

則:
- a_g = (R_g − m)/σ;
- 雙向置中項 ℓ_{gk} = (r_{gk} − R_g − m_k + m)/σ;
- **a_g + λℓ_{gk} = (1 − λ)a_g + λ(r_{gk} − m_k)/σ。**

這個恆等式有四個意涵:
1. **ℓ_{gk} 就是 G×T 雙因子配置(無重複)的交互作用殘差**,也就是 Tukey(1949)「non-additivity」所用的殘差。同一個運算在多變量分析中稱為 double centring(Gower 1966)。這不是新數學。
2. **把「同一秒的組內平均」當作逐秒 baseline,是 control variate / baseline 的標準用法**(Lavenberg & Welch 1981;Glynn & Szechtman 2002;Weaver & Tao 2001;Greensmith et al. 2004;RLOO)。
3. **A6 = 整段 advantage 與逐位置組內 advantage 的凸組合。** 同族的有:LongCat(λ = 1、分母為 σ^max)、RLinf 的 frame 模式(λ = 1、逐幀 std)、SpatialFlow-GRPO、SCANNER、When-FG、LoCA(單向置中)。
4. **A6 與這些工作的數學差異只剩兩點:**
   - 局部 reward 與整段 reward 來自同一個 RM;
   - 分母共用整段 σ。

   兩者合起來,才使任意 λ 下都同時成立「時間平均 = a_g」與「每秒組內和 = 0」。這是**性質層級**的差異,不是新的估計量族。

**本專案其他元件的出處:**
- 保持整段平均的投影(A7)用的是 capped simplex 投影(Wang & Lu 2015)。
- 「保持最優策略的重分配」可援引 ABC 一類的論證。

---

## 4. Reward hacking 與 over-optimization

### 4.1 一般理論與 LLM 證據

**過度最佳化的規律與定義:**
- Gao et al.(2023):代理 RM 的過度最佳化遵循隨 KL 距離變化的 scaling law。依先前閱讀,作者也發現 KL 懲罰的效果類似 early stopping(部)。
- reward hacking 的形式定義:Skalse et al.(2022)(書)。

**緩解方法:**
- RM ensemble 能緩解(Coste et al. 2024),但不能消除(Eisenstein et al. 2024);weight averaging 見 WARM(Ramé et al. 2024)(書)。

**以偏離大小為基礎的約束有其極限:**
- Kwa et al.(2024)(摘):reward 誤差為重尾時,KL 正則無法防止 Goodhart。
- Laidlaw et al.(2025)(部):正則應量在 occupancy measure 上,動作分布的小改變可以造成狀態分布的大改變。

**偏離集中在少數位置(LLM):**
- Qi et al.(2025):對齊後的 KL 集中在前幾個 token,並提出逐位置 β_t。
- URIAL(Lin et al. 2023)。
- Sparse but Critical(Meng et al. 2026):把少數高偏離 token 換回 base,RL 的收益就消失(部)。

### 4.2 擴散模型

- TDPO-R(Zhang et al. 2024):從 inductive / primacy bias 角度處理過度最佳化。
- Jena et al.(2025):reward 與多樣性的取捨。
- BRAID(Uehara et al. 2024):保守微調。
- DAS(Kim et al. 2025):推論期對齊而不過度最佳化。
- GARDO、GRPO-Guard、Pref-GRPO(Wang et al. 2025)、NormGuard、DFR。
- AGA 與 CRD 的第三方結果顯示,NFT 類方法在單一 reward 上會過度最佳化(部)。

### 4.3 音樂

**已有的一般層級證據:**
- MusicRL:品質 RM 與偏好 RM 互相拉扯;
- TuneJury:reward 上升伴隨 fidelity 漂移;
- MR-FlowDPO:多 reward 中某些軸被過度最佳化;
- Rubric-T2M:單一評估器最佳化會劣化其他評估器;
- GAPT。

**在我們搜尋範圍內未見:**
- 「音樂 RM 系統性懲罰自然淡出,而逐秒 credit 把這個偏差放大成集中的更新方向」的報告。

### 4.4 與本專案的對應

| 本專案觀察(REAL) | 已有的同類現象 | 我們多出的部分 |
|---|---|---|
| A6 讓 RM 上升,獨立品質下降(PQ −0.27,4 seeds) | Gao(proxy 與 gold 分離)、Rubric-T2M(跨評估器退化)、When-FG(固定 λ 被 process reward 利用) | 機制鏈的量測:RM 尾段偏差 → 逐秒 credit → 偏離集中在尾段 → 獨立品質下降 |
| 偏離是 A3 的 9.7 倍,78% 在最後 5 秒 | LLM 的 KL 集中(Qi、URIAL、Sparse but Critical) | 音訊擴散上逐秒的量測,以及「credit 設計 → 偏離形狀」的連結 |
| RM 罰自然淡出 5.4 個主體 SD;Audiobox PQ 不罰 | 旁證:LoCA 的尾端靜音失敗定義、MR-FlowDPO 的靜音閾值 | 對特定 RM 的反事實探針 |

---

## 5. Trust region 與自適應正則;Adam 二階動差動態

### 5.1 Trust region 與 natural gradient

**理論骨架:**
- Natural policy gradient(Kakade 2001)與 CPI(Kakade & Langford 2002)。
- TRPO(Schulman et al. 2015)(部):
  - 理論下界用的是 max-KL,實作改用平均 KL;
  - 二次近似下,搜尋方向與預算 δ 無關,δ 只決定步長。

  本專案「全域懲罰只縮放、不改形狀」的命題,是這條幾何的直接應用,不是新定理。

**懲罰係數的自適應:**
- PPO(Schulman et al. 2017):adaptive KL penalty。作者報告它比 clipping 差。
- Ziegler et al.(2019):對數空間的比例控制器,讓 KL 追蹤目標值。本專案控制器的對數空間更新與此一階相同。

**實作與替代形式:**
- Engstrom et al.(2020):實作細節大幅影響 trust region 是否真被維持。
- Otto et al.(2021):逐 state 的可微 trust region。
- MDPO(Tomar et al. 2020)(書)。

### 5.2 約束 RL:Lagrangian、PID、CVaR、約束聚合

**Lagrangian 與 dual 更新:**
- CMDP 的 Lagrangian 理論:Altman 1999。
- CPO(Achiam et al. 2017)。
- RCPO(Tessler et al. 2019):dual 變數的投影梯度上升,單一純量約束。

**PID 與 PI 控制器:**
- PID Lagrangian(Stooke et al. 2020)(部):傳統 dual 更新等於積分控制,因此會**振盪與過衝**;加入比例、微分項可以阻尼。更新是加法式,不在對數空間。
- νPI(Sohrabi et al. 2024)(摘):延伸 Stooke 的 PI 觀點,討論把常見的最小化技巧用在 dual 上可能加劇振盪。
- APD(Chen et al. 2024)(摘):primal 學習率與 Lagrange 乘子互相耦合,提出兩者聯合自適應。這與本專案 DMA6(以學習率匹配取代 dual)概念相近。

**CVaR 與平均到 max 的內插:**
- CVaR 的凸表示:Rockafellar & Uryasev 2000;RL 中的 CVaR 約束:Chow et al. 2018。
- TERM(Li et al. 2021)在平均與 max 之間連續內插。
- 注意:本專案的 CVaR_k 是對**確定的 30 個秒**取「前 k 大的平均」,**不是**對軌跡隨機性取尾部風險。兩者同名,物件不同。

**約束聚合:**
- 把大量局部約束以 p-norm(冪平均)或 KS 函數聚合成一條,是結構最佳化中應力約束的經典做法(Le et al. 2010)。
- 本專案時間信任域的逐秒有效權重 ρ_t = (D̄_t/M_p)^{p−1},正是冪平均 M_p 對 D_t 的梯度。p = 1 退化為全域平均,p → ∞ 趨近 max。

### 5.3 逐位置的 trust region / KL

| 工作 | 內容 | 與本專案的差異 |
|---|---|---|
| Qi et al. 2025 | 逐位置固定排程的 β_t | LLM、SFT;權重是固定排程,不依當下偏離大小 |
| TwDPO(Huang et al. 2026) | 由 attention 決定的逐 token KL 權重,作者稱之為局部自適應 trust region | 權重來自 attention,不是偏離大小;DPO |
| SparsePO(Christopoulou et al. 2025)、KL-Cov(Cui et al. 2025) | 學出的逐 token 遮罩;只對 covariance 前 k 的 token 加 KL | 「只罰 top-k」與 CVaR_k 同型,挑選準則不同 |
| Trust Region Masking(Li et al. 2025) | 以 max token KL 建立理論與遮罩;依先前閱讀,只用 max 或只用平均都失敗,並用才穩定 | 對象是 rollout 策略 vs 訓練策略,不是 reference |
| TROLL(Becker et al. 2026)、GSPO(Zheng et al. 2025) | token 層級 trust region;序列層級 ratio | LLM |
| **MORPH** | 逐樂段 KL + dual 預算,**均勻**聚合 | 最接近。差異:峰值敏感聚合 vs 均勻;逐秒 vs 樂段;forward-process velocity MSE vs SDE Gaussian KL |

### 5.4 Adam 二階動差

**標準背景:**
- Adam 的 v 是 g² 的指數移動平均,記憶長度約為 1/(1 − β₂)(Kingma & Ba 2015)。
- AdamW 把 weight decay 從梯度中解耦(Loshchilov & Hutter 2019)。
- AMSGrad 分析了 v 的記憶對收斂的影響(Reddi et al. 2018)。

**v 與當下梯度脫鉤:**
- **Bai et al.(2026,ICML)**(摘):loss spike 的根源在 Adam 的二階動差估計器。當 v_t 無法追蹤當下的 g_t²,v 會自主衰減,使 preconditioned Hessian 的最大特徵值長時間超過 2/η。
- 其他關於 Adam 不穩定的工作:Molybog et al. 2023、Wortsman et al. 2024、Takase et al. 2025(書)。

**本專案的觀察與這些文獻的關係:**
- **方向相反、機制同源。**
  - Bai et al. 的情形:g² ≪ v,v 衰減,有效步長變大,出現 spike。
  - 本專案(PDA6)的情形:dual 係數過衝(15 → 138),懲罰梯度短暫暴增,v 被灌大,有效步長變小,策略凍結。
  - 兩者都是「v 不追蹤當下 g²」。
- **恢復時間的閉式式子**(F(t) = 1 + Aβ₂^{t−s}/(1 − β₂^t))是 Adam 偏差校正 EMA 的初等代數,不是新理論。
- **在我們搜尋範圍內,未見有人報告「Lagrangian 過衝 → primal 二階動差灌大 → 凍結」。**
  - Stooke 與 νPI 談的是 dual 本身的振盪;
  - νPI 討論 Adam 用在 **dual** 上的問題;
  - 本專案的問題在 **primal**(LoRA)的 Adam 狀態。

### 5.5 可能削弱時間信任域的反面證據

1. **大小比形狀重要?** Gao et al.:KL 懲罰類似 early stopping,品質主要由偏離量決定。所以時間信任域必須在**相同全域偏離 G** 下與全域約束比較。不過,Flow-GRPO 在擴散模型上主張 KL 不等於 early stopping,兩邊證據衝突。
2. **以偏離大小為基礎的約束無法防止 hacking。** Kwa et al.:重尾 reward 誤差下,任何這類約束都無法保證。
3. **非均勻預算可能有害。** VideoAlign:非均勻 β_t 導致 hacking。
4. **形狀可能不重要。** TRPO:max 與平均 KL 效果相似(只在小任務上測過)。
5. **被壓掉的集中偏離可能正是有用的改變。** Sparse but Critical 的結果暗示這一點。本專案 A6 的尾段偏離包含「取消淡出」;這次 Audiobox PQ 不罰淡出,支持它主要是 hack,但仍需人耳驗證。

---

## 6. 音樂評估指標與已知偏差

| 指標 | 來源 | 量什麼 | 已知偏差與批評 | 對本專案的意涵 |
|---|---|---|---|---|
| **FAD**(VGGish) | Kilgour et al. 2019;VGGish:Hershey et al. 2017 | 嵌入分布的 Fréchet 距離 | 假設高斯;有限樣本偏差(Chong & Forsyth 2020 的 FID 分析;Gui et al. 2024 提出 FAD∞);依先前閱讀,VGGish 對音樂品質的相關性弱(Gui et al. 2024);Tailleur et al.(2024)發現環境音上 VGGish FAD 與感知的相關 < 0.1(摘) | 每格 24 個 prompt,FAD 幾乎不可用,只能作輔助並明列 n |
| **FAD∞ 與樣本數** | Gui et al. 2024;Aristorenas 2026(摘);Chen et al. 2026(書) | 外推到無限樣本 | 從固定語料重抽樣不會提供新的獨立錄音,frame 層級的 FAD∞ 仍有有限語料偏差(Aristorenas 用 ESC-50 驗證,**不是音樂**) | 不同 n 的 FAD 不可比 |
| **FD-MERT** | MERT:Li et al. 2024;fadtk 實作 | 以 MERT 特徵算 FD | 沒有標準層數;依先前閱讀,Gui et al. 2024 認為較低層較佳 | **我們的 RM 用凍結 MERT 特徵,FD-MERT 與 RM 共用表徵,不是獨立證據** |
| **FD-CLAP** | LAION-CLAP:Wu et al. 2023 | 以 CLAP 特徵算 FD | checkpoint 不同,數值就不同;AIME 研究認為音樂版 CLAP 的 FAD 與人類偏好較一致(部) | 必須明列 checkpoint |
| **KID / CMMD** | Bińkowski et al. 2018;Jayasumana et al. 2024 | 不偏的 MMD;不假設高斯 | KID 在音訊上沒有標準實作(依先前查詢) | 可作 FAD 的穩健替代 |
| **CLAP score** | LAION-CLAP;MS-CLAP:Elizalde et al. 2022 | 文字與音訊嵌入的 cosine | 依先前閱讀,MAD 研究中與人類偏好的 Kendall τ 只有約 0.10;各實作的 checkpoint 與長音訊處理不同 | 只比相對差,不跨研究比絕對值 |
| **MuQ-MuLan** | MuQ:Zhu et al. 2025;MuLan:Huang et al. 2022 | 文字與音樂的對齊 | 在我們搜尋範圍內未見與人類偏好的一致性研究;權重為非商業授權;訓練資料不公開 | 是我們最主要的文字對齊指標,但沒有外部效度證據 |
| **Audiobox Aesthetics**(PQ / CE / CU / PC) | Tjandra et al. 2025 | 四軸無參照美學分數 | 10 秒滑窗、依長度加權平均;依先前閱讀,DiffRhythm+ 提到它可能高估;MR-FlowDPO 拿它當 reward,一旦被最佳化就不再獨立 | 我們只用作評估、不當 reward。本專案實測:它的 PQ 不罰自然淡出,CE 會罰。**必須逐軸報告** |
| **KL-PaSST** | PaSST:Koutini et al. 2022;用法見 Copet et al. 2023、Evans et al. 2025、Liu et al. 2024 | 生成音訊與參考音訊的 AudioSet 標籤分布 KL | 依先前閱讀,各實作的方向、softmax / sigmoid、池化方式不同;需要逐 prompt 配對的真實音訊;MusicCaps 部分來自 AudioSet 訓練集,有污染風險(推論) | 我們沒有逐 prompt 的參考音訊,不採用 |
| **MQAScore** | Lee et al. 2026(摘;ICASSP 2027 投稿中的預印本) | 用 large audio-language model 對 5 個維度的原子概念回答是 / 否的機率,衡量**文字對齊** | 名稱容易誤會,它**不是**音質指標;它繼承 audio-language model 的偏差;尚未經同儕審查 | 只能當文字對齊的細粒度補充 |
| **PAM** | Deshmukh et al. 2024(摘) | 以 prompt 讓 audio-language model 評音質 | 同樣依賴 audio-language model | 可作參考 |
| **人評** | 自動指標與人類偏好的落差見 Zhang et al. 2025(摘);依先前閱讀,Rubric-T2M 只有 7 位聽者、52 次判斷 | — | 自動指標(含 MAD 等參照式指標)與人類偏好之間有明顯落差(Zhang et al. 2025) | 本專案的盲聽素材已備妥,**尚未收資料** |

**評估面的三個結論:**
1. 單一評估器被最佳化後會失去獨立性(Rubric-T2M、MR-FlowDPO)。本專案的 RM 與 FD-MERT 共用 MERT,所以 FD-MERT 只能當輔助證據。
2. 各自動指標與人類偏好的一致性在不同研究中不一致(AIME 與 MAD 的結論不完全相同),所以必須用多指標加上人評。
3. 每格 24 個 prompt 時,FAD / FD 類指標不可靠。逐樣本平均的指標(PQ、CLAP、MuQ)可以用 bootstrap CI,但 CI 才是依據。

---

## 7. 貢獻定位

### 7.1 借來的工具(不是我們的原創)

| 工具 | 標準出處 | 本專案怎麼用 |
|---|---|---|
| 雙向置中(double centring)/ 雙因子 ANOVA 交互作用殘差 | Tukey 1949;Gower 1966 | A6 的局部項 ℓ_{gk} |
| 逐位置 baseline / control variate | Lavenberg & Welch 1981;Glynn & Szechtman 2002;Weaver & Tao 2001;Greensmith et al. 2004 | 同一秒的組內平均 |
| 整段 + 局部 advantage 的凸組合 | When-FG、SpatialFlow-GRPO、SCANNER、LongCat、LoCA | A6 = (1−λ)a + λ·逐秒 advantage |
| 保持平均的箱形投影 | capped simplex 投影(Wang & Lu 2015) | A7 |
| Lagrangian dual、投影 dual 上升 | Altman 1999;Tessler et al. 2019;Achiam et al. 2017 | PDA6 的全域約束 |
| PID / PI 控制的乘子更新 | 古典控制;在約束 RL 中的用法見 Stooke et al. 2020、Sohrabi et al. 2024 | 控制器 v2 / v3 |
| 對數空間的自適應 KL 係數 | Ziegler et al. 2019;PPO | 控制器的對數空間更新 |
| 冪平均 / p-norm 約束聚合 | Le et al. 2010;TERM(Li et al. 2021) | 時間信任域 M_p 與 ρ_t |
| CVaR | Rockafellar & Uryasev 2000;Chow et al. 2018 | CVaR_k(前 k 秒平均;物件不同,見 §5.2) |
| 「預算只改步長、不改方向」 | TRPO 的 natural-gradient 幾何;Kakade 2001 | 時間信任域的動機命題 |
| Adam 二階動差的 EMA 記憶 | Kingma & Ba 2015;Reddi et al. 2018;Bai et al. 2026 | 凍結機制的閉式分析 |
| 速度場 MSE 當 reference 偏離 | Flow-GRPO;ORW-CFM-W2;CRD | D_t 的定義 |
| 平均填補(mean imputation) | 標準資料處理 | R0-body:尾段 6 秒 reward 換成主體平均 |

### 7.2 定位表

**欄位定義:**
- **欄 1:已確認的發現。** 只寫真實訓練與評估的資料,數字取自本里程碑報告的其他章節。
- **欄 2:可能原創的方向。** 一律寫成「在我們搜尋範圍內未見」。
- **欄 3:尚未證明的新演算法或理論。**
- **欄 4:要寫成論文還缺什麼。**

| 主題 | 欄 1:已確認的發現(REAL) | 欄 2:可能原創的方向 | 欄 3:尚未證明 | 欄 4:論文還缺什麼 |
|---|---|---|---|---|
| **時間 credit 與獨立品質** | A6 − A3:PQ −0.27 [−0.43, −0.10](4 個訓練 seed 統合)、CU −0.54、MuQ −0.076;88% 的曲子取消淡出;RM 分數上升 | 在音樂擴散 RL 上量出「RM 局部偏差 → 逐秒 credit → 集中更新 → 獨立品質下降」的完整機制鏈。在我們搜尋範圍內未見於音樂。LLM agent 已有經驗前例(When-FG),所以**只能主張音樂/擴散上的實證與量測方法** | 偏差放大條件的理論(細粒度 credit 何時放大 RM 局部偏差):目前只有合成 Monte Carlo 驗證 | 每臂 ≥ 3–5 個 seed;人評;baseline 要含:RLinf 的 frame / video 模式、LoCA 式單向置中、SpatialFlow / When-FG 式逐位置 std、When-FG 的 λ 衰減;換一個 RM 重做(如 TuneJury 類) |
| **偏離集中在尾段** | 在 128 個共同固定狀態上,A6 的速度場偏離是 A3 的 9.7 倍 [8.7, 10.9];多出的偏離 78% 在最後 5 秒 | 在音訊擴散上逐秒量測 reference 偏離,並連結到 credit 設計。在我們搜尋範圍內未見。LLM 已有「KL 集中」的觀察(Qi、URIAL、Sparse but Critical),集中現象本身不是新的 | — | 速度場偏離 ≠ 輸出音訊的逐秒改變(Laidlaw 的警告;latent 與 decoder 會跨秒混合),需要在解碼後的音訊上量測;多個 checkpoint、多個 seed |
| **RM 的淡出 / 尾段偏差** | base 的自然淡出被 RM 罰 5.4 個主體 SD;Audiobox PQ 不罰(+0.16,CI 含 0),CE 罰 2.3、CU 罰 0.5。所以 RM 的懲罰是「放大」,不是「全錯」 | 音樂 RM 對自然淡出的系統性懲罰,在我們搜尋範圍內未見直接報告(只有 LoCA、MR-FlowDPO、Rubric 的旁證) | 這個偏差是否普遍存在於其他音樂 RM(TuneJury、以 Audiobox 當 reward 等) | 跨 RM 探針;淡出的人耳判斷;RM 以整段標籤訓練,逐秒輸出的定位能力尚未驗證 |
| **R0-body 修正** | 2×2 factorial 交互作用 I_PQ = +0.52 [+0.30, +0.75](加入 seed 間變異後為 [+0.21, +0.84]);對 A3 +0.04,對 A6 +0.56;R0A6 的 RM 增益移回主體。**只有一個訓練 seed**,另一個 seed 待補 | 在 credit 之前修正 reward 的已知偏差區段,並用 factorial 證明修正只作用在時間 credit 上。這個「診斷 + 修正」的組合在我們搜尋範圍內未見。填補本身是標準手法 | 自動化版本:依外部評估器估計逐秒偏差上界後做收縮;Huber 式截斷後再雙向置中(目前只有合成實驗排程) | 補 seed;尾段窗長(6 秒)的敏感度;其他做法(只遮罩、零權重、只降局部項)的消融;確認它沒有壓掉合理的結尾;人評 |
| **全域 dual × AdamW** | 控制器 v2 的係數過衝(15 → 138),AdamW 二階動差被灌大,策略凍結;閉式解顯示恢復時間遠長於訓練長度。DMA6(降 lr 匹配偏離)救回 83% 的 PQ 損失,剩下的 −0.08 依預先登記判為「不確定」 | 在擴散 RL 的 reference 偏離約束中,記錄「dual 過衝 → primal 二階動差灌大 → 凍結」的機制鏈。元件都已知(§5.4),連結在我們搜尋範圍內未見 | 解耦懲罰(懲罰梯度不進 Adam 的 v);控制器 v3 | 控制器重播模型;比較 PID(Stooke)、νPI、對數空間 P(Ziegler)、投影 dual(RCPO)在 Adam 下的行為;多 seed;完整報告 v̂ 診斷 |
| **時間信任域(PD3A6 p = 1 vs M23A6 p = 2)** | 尚無結果(執行中) | 把 reference 偏離沿輸出音訊時間拆開,以峰值敏感泛函(M_p、CVaR_k)搭配單一乘子作為 trust region。在我們搜尋範圍內,擴散 / flow RL 中未見。最接近的是 MORPH 的均勻樂段 KL 預算、Qi / TwDPO 的逐 token 加權 KL、TRM 的 max token KL | PD3A6 / M23A6 本身 | 在**相同全域偏離 G** 下比較(回應 Gao 的「KL 類似 early stopping」);p ∈ {1, 2, ∞} 與 CVaR;仿 TRM 的「平均 + 峰值」混合;與 MORPH 式均勻樂段預算對照 |
| **公平調參的 DDPO** | seed 42 上 DDPO(lr 3×10⁻⁴)相對 A0 的 CE +0.40 撐過 Holm;PQ +0.18 撐不過 | 無(方法是標準的) | — | 與 R0A6 放在同一面板比較;多 seed |
| **評估協定** | 多個獨立評估器(Audiobox 逐軸、MuQ-MuLan、兩種 CLAP、FAD、多樣性、淡出率) | 無 | — | FAD 需要更大的 n 並明列 n;明說 FD-MERT 與 RM 共用 MERT;MuQ-MuLan 缺人類一致性證據;人評 |

### 7.3 最大的三個定位風險

**1. MORPH(Meng 2026,Zenodo,DOI 10.5281/zenodo.24751671)**
- **重疊:**
  - 音樂 flow matching 上的 RL;
  - credit 沿音樂時間(樂段)與 flow time 兩軸分配;
  - leave-one-out baseline,尺度只用先前批次計算;
  - 逐樂段 reference KL 加 dual 預算。
- **它同時碰到本專案兩條主線:** 時間 credit 與時間結構的 trust region。
- **差異:**
  - credit 來自 counterfactual 分支,不是 RM 逐秒分數;
  - 用 PPO 式目標,不是 NFT;
  - 沒有雙向置中;
  - KL 是均勻聚合,不是峰值敏感聚合;
  - 單位是樂段,不是秒。
- **可信度:** 單一作者、未經同儕審查、沒有程式碼。但時間早於本專案的公開紀錄,**任何投稿都必須正面比較**。

**2. Rubric-T2M(Wang et al. 2026)、ACE-Step 1.5 與 RLinf 程式庫**
- **重疊:**
  - 同一系列的 base 加 LoRA 加 DiffusionNFT,G = 4、30 秒、batch std;
  - 「單一評估器最佳化會劣化其他評估器」已被報告;
  - RLinf 的開源程式已有逐 frame-chunk advantage 到 NFT 逐位置權重的相同映射。
- **後果:** 基線與逐 frame NFT 權重本身都不能主張新穎;貢獻只能落在 credit 的結構、RM 偏差的診斷與修正、約束的動態。

**3. 細粒度 credit 文獻族**
- **When-FG:** 已在經驗上做過「固定 λ 被有偏 reward 利用、λ 衰減可緩解」。
- **SpatialFlow-GRPO、SCANNER、LongCat、LoCA:** 已有與 A6 同族的凸組合 credit。
- **逐位置 KL 文獻:** Qi et al. 2025、TwDPO、TRM 已有逐位置 / 峰值 KL 的想法。

審稿人可能把 A6 看成「已知族的一個參數化」,把時間信任域看成「逐 token KL 換成逐秒」。回應方式必須是:精確性質(§3.4)、音樂特有的偏差證據(§4.4),以及在相同 G 下的對照實驗。

### 7.4 措辭規則

- 不寫「首次」「第一個」「novel」。改寫成「在我們搜尋範圍內未見」,並附上搜尋範圍(§9)。
- 雙向置中、Lagrangian dual、PID 控制器、p-norm 聚合、CVaR、Adam 動差分析一律標出處(§7.1),不寫成我們的方法貢獻。
- 「參考偏離」不稱為 KL。
- 只有一個 seed 的結果(R0-body、PDA6、DMA6、DDPO)要寫明 seed 數。

---

## 8. 參考文獻

**格式:** 作者. 標題. venue 年份. 識別碼。

**標記:**
- 「✓」:2026-12-15 已核對標題、作者、年份。
- 括號內是 venue 的證據來源:
  - [arXiv 註]:arXiv 的 comment 或 journal_ref;
  - [PMLR] / [JMLR] / [NeurIPS 頁]:官方頁面;
  - [S2]:Semantic Scholar 紀錄。

  沒有標 venue 的,只引 arXiv 版本。
- 閱讀深度見 §0.2。

### 8.1 Diffusion / flow RL

- Black, K., et al. Training Diffusion Models with Reinforcement Learning. ICLR 2024. arXiv:2305.13301. ✓ [S2]
- Fan, Y., et al. DPOK: Reinforcement Learning for Fine-tuning Text-to-Image Diffusion Models. NeurIPS 2023. arXiv:2305.16381. ✓ [arXiv 註]
- Zhang, Y., et al. Large-scale Reinforcement Learning for Diffusion Models. arXiv:2401.12244, 2024. ✓
- Xu, J., et al. ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation. NeurIPS 2023. arXiv:2304.05977. ✓ [S2]
- Clark, K., et al. Directly Fine-Tuning Diffusion Models on Differentiable Rewards (DRaFT). ICLR 2024. arXiv:2309.17400. ✓ [arXiv 註]
- Prabhudesai, M., et al. Aligning Text-to-Image Diffusion Models with Reward Backpropagation (AlignProp). arXiv:2310.03739, 2023. ✓
- Wallace, B., et al. Diffusion Model Alignment Using Direct Preference Optimization. CVPR 2024. arXiv:2311.12908. ✓ [S2]
- Yang, K., et al. Using Human Feedback to Fine-tune Diffusion Models without Any Reward Model (D3PO). CVPR 2024. arXiv:2311.13231. ✓ [arXiv 註]
- Li, S., et al. Aligning Diffusion Models by Optimizing Human Utility (Diffusion-KTO). NeurIPS 2024. arXiv:2404.04465. ✓ [S2]
- Rafailov, R., et al. Direct Preference Optimization: Your Language Model is Secretly a Reward Model. NeurIPS 2023. arXiv:2305.18290. ✓ [S2]
- Zheng, K., et al. DiffusionNFT: Online Diffusion Reinforcement with Forward Process. ICLR 2026(Oral). arXiv:2509.16117;程式碼 github.com/NVlabs/DiffusionNFT。✓ [arXiv 註]
- Liu, J., et al. Flow-GRPO: Training Flow Matching Models via Online RL. NeurIPS 2025. arXiv:2505.05470. ✓ [S2]
- Xue, Z., et al. DanceGRPO: Unleashing GRPO on Visual Generation. arXiv:2505.07818, 2025. ✓
- Li, J., et al. MixGRPO: Unlocking Flow-based GRPO Efficiency with Mixed ODE-SDE. arXiv:2507.21802, 2025. ✓
- He, X., et al. TempFlow-GRPO: When Timing Matters for GRPO in Flow Models. ICLR 2026. arXiv:2508.04324. ✓ [S2]
- Li, Y., et al. BranchGRPO: Stable and Efficient GRPO with Structured Branching in Diffusion Models. arXiv:2509.06040, 2025. ✓
- Wang, J., et al. GRPO-Guard: Mitigating Implicit Over-Optimization in Flow Matching via Regulated Clipping. arXiv:2510.22319, 2025. ✓
- Xue, S., et al. Advantage Weighted Matching: Aligning RL with Pretraining in Diffusion Models. ICML 2026. arXiv:2509.25050. ✓ [arXiv 註]
- Domingo-Enrich, C., et al. Adjoint Matching: Fine-tuning Flow and Diffusion Generative Models with Memoryless Stochastic Optimal Control. arXiv:2409.08861, 2024. ✓
- Uehara, M., et al. Fine-Tuning of Continuous-Time Diffusion Models as Entropy-Regularized Control. arXiv:2402.15194, 2024. ✓
- Wan, Z., et al. DiffusionART: Efficient, Stable and Scalable Reinforcement of Diffusion Models. arXiv:2610.12572, 2026. ✓
- Xu, Y., et al. Designing Reinforcement Learning for Diffusion Models: A Unified Path-Space View. NeurIPS 2026. arXiv:2608.14430. ✓ [arXiv 註]
- Cao, P., et al. When Anchors Shift the Target: Advantage-Gated Adaptation for Diffusion Reinforcement Learning. arXiv:2611.23038, 2026. ✓
- Zhu, Y., et al. Diffusion Reinforcement Learning via Centered Reward Distillation. arXiv:2603.14128, 2026. ✓
- Fan, J., et al. Online Reward-Weighted Fine-Tuning of Flow Matching with Wasserstein Regularization. ICLR 2025. arXiv:2502.06061. ✓ [S2]
- Fan, J., et al. Adaptive Divergence Regularized Policy Optimization for Fine-tuning Generative Models. arXiv:2510.18053, 2025. ✓
- Zhang, Z., et al. Confronting Reward Overoptimization for Diffusion Models: A Perspective of Inductive and Primacy Biases (TDPO-R). ICML 2024. arXiv:2402.08552. ✓ [arXiv 註]
- Liu, J., et al. Improving Video Generation with Human Feedback (VideoAlign / Flow-DPO). arXiv:2501.13918, 2025. ✓
- Passaro, R., et al. Distribution-Based Regularization for Reward Fine-Tuning Diffusion and Flow Models. arXiv:2610.24897, 2026. ✓
- Pan, T., et al. NormGuard: Reward-Preserving Norm Constraints in Flow-Matching Reinforcement Learning. arXiv:2606.27771, 2026. ✓
- He, H., et al. GARDO: Reinforcing Diffusion Models without Reward Hacking. arXiv:2512.24138, 2025. ✓
- Xing, X., et al. Focus-N-Fix: Region-Aware Fine-Tuning for Text-to-Image Generation. CVPR 2025. arXiv:2501.06481. ✓ [S2]
- Lipman, Y., et al. Flow Matching for Generative Modeling. ICLR 2023. arXiv:2210.02747. ✓ [S2]
- Hu, E. J., et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022. arXiv:2106.09685. ✓ [S2]

### 8.2 音樂與音訊的 RL 與對齊

- Cideron, G., et al. MusicRL: Aligning Music Generation to Human Preferences. ICML 2024(PMLR 235). arXiv:2402.04229. ✓ [S2]
- Copet, J., et al. Simple and Controllable Music Generation (MusicGen). NeurIPS 2023. arXiv:2306.05284. ✓ [arXiv 註]
- Novack, Z., et al. DITTO: Diffusion Inference-Time T-Optimization for Music Generation. ICML 2024. arXiv:2401.12179. ✓ [arXiv 註]
- Novack, Z., et al. DITTO-2: Distilled Diffusion Inference-Time T-Optimization for Music Generation. arXiv:2405.20289, 2024. ✓
- Uehara, M., et al. Reward-Guided Iterative Refinement in Diffusion Models at Test-Time with Applications to Protein and DNA Design. arXiv:2502.14944, 2025. ✓
- Kim, Y., et al. Lookahead Sample Reward Guidance for Test-Time Scaling of Diffusion Models (LiDAR). ICML 2026. arXiv:2602.03211. ✓ [arXiv 註]
- Majumder, N., et al. Tango 2: Aligning Diffusion-based Text-to-Audio Generations through Direct Preference Optimization. ACM MM 2024. arXiv:2404.09956. ✓ [arXiv 註]
- Liao, H., et al. BATON: Aligning Text-to-Audio Model with Human Preference Feedback. arXiv:2402.00744, 2024. ✓
- Bai, Y., et al. DRAGON: Distributional Rewards Optimize Diffusion Generative Models. TMLR 2025. arXiv:2504.15217. ✓ [arXiv 註]
- Ziv, A., et al. MR-FlowDPO: Multi-Reward Direct Preference Optimization for Flow-Matching Text-to-Music Generation. arXiv:2512.10264, 2025. ✓
- Chen, H., et al. DiffRhythm+: Controllable and Flexible Full-Length Song Generation with Preference Optimization. ASRU 2025. arXiv:2507.12890. ✓ [S2]
- Zhang, H., et al. Towards Hallucination-Free Music: A Reinforcement Learning Preference Optimization Framework for Reliable Song Generation. arXiv:2508.05011, 2025. ✓
- Wang, P., et al. Rubric-Based Optimization for Text-to-Music Generation. arXiv:2610.03589, 2026. ✓
- Gong, J., et al. ACE-Step: A Step Towards Music Generation Foundation Model. arXiv:2506.00045, 2025. ✓
- Gong, J., et al. ACE-Step 1.5: Pushing the Boundaries of Open-Source Music Generation. arXiv:2602.00744, 2026. ✓
- Kim, Y., et al. TuneJury: An Open Metric for Improving Music Generation Preference Alignment. arXiv:2606.17006, 2026. ✓
- Kim, Y., et al. Improving Text-to-Music Generation with Human Preference Rewards. arXiv:2606.21670, 2026(ICME 2026 Grand Challenge 報告). ✓ [arXiv 註]
- Zhuang, J., et al. MuseCritic: Learning Multi-Aspect Song Rewards through Natural-Language Aesthetic Critiques. arXiv:2608.11755, 2026. ✓
- Liu, J., et al. LoCA: Local Credit Assignment for Reinforcement Learning of Autoregressive Flow-Matching TTS. arXiv:2610.28035, 2026. ✓
- Meng, R. MORPH: Bi-Temporal Online Reinforcement Learning for Structure-Aware Music Flow Matching. Zenodo preprint, 2026-12-02. DOI:10.5281/zenodo.24751671. ✓(DataCite)
- Wu, Y., et al. Generative Adversarial Post-Training Mitigates Reward Hacking in Live Human-AI Music Interaction (GAPT). ICLR 2026. arXiv:2511.17879. ✓ [S2]
- Li, X., et al. Resonate: Reinforcing Text-to-Audio Generation via Online Feedback from Large Audio Language Models. arXiv:2603.11661, 2026. ✓
- Gu, Y., et al. Investigating Group Relative Policy Optimization for Diffusion Transformer based Text-to-Audio Generation. arXiv:2603.01565, 2026. ✓
- Herremans, D., & Roy, A. Aligning Generative Music AI with Human Preferences: Methods and Challenges. AAAI 2026(Senior Member Track). arXiv:2511.15038. ✓ [arXiv 註]
- Kim, Y., et al. Music Arena: Live Evaluation for Text-to-Music. NeurIPS 2025 Creative AI Track. arXiv:2507.20900. ✓ [arXiv 註]
- Huang, Y., et al. Aligning Text-to-Music Evaluation with Human Preferences (MAD;MusicPrefs). ISMIR 2025. arXiv:2503.16669. ✓ [S2]
- Grötschla, F., et al. Benchmarking Music Generation Models and Metrics via Human Preference Studies (AIME). ICASSP 2025. arXiv:2506.19085. ✓ [arXiv 註]
- Yao, J., et al. SongEval: A Benchmark Dataset for Song Aesthetics Evaluation. arXiv:2505.10793, 2025. ✓
- Liu, C., et al. MusicEval: A Generative Music Dataset with Expert Ratings for Automatic Text-to-Music Evaluation. ICASSP 2025. arXiv:2501.10811. ✓ [arXiv 註]

### 8.3 Dense / temporal credit

- Williams, R. J. Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning. Machine Learning 8:229–256, 1992. DOI:10.1007/BF00992696. ✓(Crossref)
- Weaver, L., & Tao, N. The Optimal Reward Baseline for Gradient-Based Reinforcement Learning. UAI 2001. arXiv:1301.2315. ✓ [arXiv 註]
- Greensmith, E., Bartlett, P. L., & Baxter, J. Variance Reduction Techniques for Gradient Estimates in Reinforcement Learning. JMLR 5:1471–1530, 2004. ✓ [JMLR]
- Tucker, G., et al. The Mirage of Action-Dependent Baselines in Reinforcement Learning. ICML 2018. arXiv:1802.10031. ✓ [arXiv 註]
- Schulman, J., et al. High-Dimensional Continuous Control Using Generalized Advantage Estimation. ICLR 2016. arXiv:1506.02438. ✓ [S2]
- Arjona-Medina, J. A., et al. RUDDER: Return Decomposition for Delayed Rewards. NeurIPS 2019. arXiv:1806.07857. ✓ [S2]
- Harutyunyan, A., et al. Hindsight Credit Assignment. NeurIPS 2019. arXiv:1912.02503. ✓ [arXiv 註]
- Mesnard, T., et al. Counterfactual Credit Assignment in Model-Free Reinforcement Learning. ICML 2021. arXiv:2011.09464. ✓ [S2]
- Pignatelli, E., et al. A Survey of Temporal Credit Assignment in Deep Reinforcement Learning. arXiv:2312.01072, 2023. ✓
- Wu, Z., et al. Fine-Grained Human Feedback Gives Better Rewards for Language Model Training. NeurIPS 2023. arXiv:2306.01693. ✓ [arXiv 註]
- Uesato, J., et al. Solving Math Word Problems with Process- and Outcome-Based Feedback. arXiv:2211.14275, 2022. ✓
- Lightman, H., et al. Let's Verify Step by Step. ICLR 2024. arXiv:2305.20050. ✓ [S2]
- Wang, P., et al. Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations. ACL 2024. arXiv:2312.08935. ✓ [S2]
- Cui, G., et al. Process Reinforcement through Implicit Rewards (PRIME). arXiv:2502.01456, 2025. ✓
- Cheng, J., et al. Stop Summation: Min-Form Credit Assignment Is All Process Reward Model Needs for Reasoning (PURE). NeurIPS 2025. arXiv:2504.15275. ✓ [arXiv 註]
- Zhong, H., et al. DPO Meets PPO: Reinforced Token Optimization for RLHF (RTO). ICML 2025. arXiv:2404.18922. ✓ [arXiv 註]
- Chan, A. J., et al. Dense Reward for Free in Reinforcement Learning from Human Feedback (ABC). ICML 2024. arXiv:2402.00782. ✓ [S2]
- Yin, Y., et al. Segmenting Text and Learning Their Rewards for Improved RLHF in Language Model. TMLR 2025. arXiv:2501.02790. ✓ [S2]
- Zeng, Y., et al. Token-level Direct Preference Optimization. ICML 2024. arXiv:2404.11999. ✓ [S2]
- Shao, Z., et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO). arXiv:2402.03300, 2024. ✓
- Ahmadian, A., et al. Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs (RLOO). arXiv:2402.14740, 2024. ✓
- Liu, Z., et al. Understanding R1-Zero-Like Training: A Critical Perspective (Dr. GRPO). arXiv:2503.20783, 2025. ✓
- Zhao, L., Cao, Z., & Hu, X. When Fine-Grained Credit Assignment Helps and Hurts: Multimodal Agentic Reinforcement Learning through Video Editing. arXiv:2610.35497, 2026. ✓
- Chen, W., et al. S2T-RLHF: Hierarchical Credit Assignment for Stable Preference-Based RLHF. arXiv:2607.18258, 2026. ✓
- Hu, Y., et al. Direction-Aware Token Credit Assignment with Reward-Model Gradients (DATC). arXiv:2610.32772, 2026. ✓
- Rezaei, M., Lehmann, J., & Vahdati, S. Process Rewards for Outcome-Guided Reasoning Steps in LLM Reinforcement Learning (PROGRS). IJCNN 2026. arXiv:2604.02341. ✓ [arXiv 註]
- Yang, S., Chen, T., & Zhou, M. A Dense Reward View on Aligning Text-to-Image Diffusion with Preference. ICML 2024. arXiv:2402.08265. ✓ [arXiv 註]
- Liao, X., et al. CoCA: Step-level Reward for Free in RL-based T2I Diffusion Model Fine-tuning. arXiv:2505.19196, 2025. ✓
- Savani, Y., et al. Stepwise Credit Assignment for GRPO on Flow-Matching Models. CVPR 2026. arXiv:2603.28718. ✓ [arXiv 註]
- Deng, H., et al. DenseGRPO: From Sparse to Dense Reward for Flow Matching Model Alignment. ICLR 2026. arXiv:2601.20218. ✓ [arXiv 註]
- Chen, Y., et al. ReCAST: Reward Credit Assignment across Timesteps for Online Diffusion Reinforcement. arXiv:2609.13425, 2026. ✓
- Li, R., et al. Learning to Credit the Right Steps: Objective-aware Process Optimization for Visual Generation (OTCA). ACM MM 2026. arXiv:2604.19234. ✓ [S2]
- Yang, Y., et al. SpatialFlow-GRPO: Where Spatial Credit Drives Image Editing. arXiv:2606.26872, 2026. ✓
- Hu, S., et al. Blame Errant Words, Not the Canvas: Defect-Aware Spatial Credit Assignment for Visual Text Generation (SCANNER). arXiv:2610.20794, 2026. ✓
- Guo, Y., et al. ImageDoctor: Diagnosing Text-to-Image Generation via Grounded Image Reasoning. arXiv:2510.01010, 2025. ✓
- Ni, Z., et al. Seeing What Matters: Visual Preference Policy Optimization for Visual Generation (ViPO). CVPR 2026. arXiv:2511.18719. ✓ [S2]
- Yu, S., & Lu, C. CAST: Causal Advantage-Structured Training with Spatially Grounded Compositional Rewards for Diffusion Models. arXiv:2609.39441, 2026. ✓
- Yang, Y., et al. ReSC-Flow-GRPO: Reward-Guided Spatial Credit Assignment for Flow-Based Policy Optimization. arXiv:2609.32340, 2026. ✓
- Meituan LongCat Team, et al. LongCat-Video-Avatar 1.5 Technical Report. arXiv:2605.26486, 2026. ✓
- Wu, Z., et al. DenseDPO: Fine-Grained Temporal Preference Optimization for Video Diffusion Models. NeurIPS 2025(Spotlight). arXiv:2506.03517. ✓ [arXiv 註]
- Wang, S., et al. Harness Local Rewards for Global Benefits: Effective Text-to-Video Generation Alignment with Patch-level Reward Models (HALO). arXiv:2502.06812, 2025. ✓
- Wang, Y., et al. Token-Level Video Reinforcement Learning (TVRL). arXiv:2610.01973, 2026. ✓
- Zhang, G., et al. OmniNFT: Modality-wise Omni Diffusion Reinforcement for Joint Audio-Video Generation. arXiv:2605.12480, 2026. ✓
- Yu, C., et al. RLinf: Flexible and Efficient Large-scale Reinforcement Learning via Macro-to-Micro Flow Transformation. arXiv:2509.15965, 2025;程式庫 github.com/RLinf/RLinf。✓(程式庫以 GitHub API 確認存在)
- Wang, S., et al. π-StepNFT: Wider Space Needs Finer Steps in Online RL for Flow-based VLAs. arXiv:2603.02083, 2026. ✓
- Yao, J., et al. Fine-grained Preference Optimization Improves Zero-shot Text-to-Speech (FPO). IEEE TASLP. arXiv:2502.02950. ✓ [arXiv 註]

### 8.4 Reward hacking 與 over-optimization

- Gao, L., Schulman, J., & Hilton, J. Scaling Laws for Reward Model Overoptimization. ICML 2023. arXiv:2210.10760. ✓ [S2]
- Skalse, J., et al. Defining and Characterizing Reward Hacking. NeurIPS 2022. arXiv:2209.13085. ✓ [S2]
- Coste, T., et al. Reward Model Ensembles Help Mitigate Overoptimization. ICLR 2024. arXiv:2310.02743. ✓ [arXiv 註]
- Eisenstein, J., et al. Helping or Herding? Reward Model Ensembles Mitigate but do not Eliminate Reward Hacking. COLM 2024. arXiv:2312.09244. ✓ [arXiv 註]
- Ramé, A., et al. WARM: On the Benefits of Weight Averaged Reward Models. ICML 2024. arXiv:2401.12187. ✓ [S2]
- Kwa, T., Thomas, D., & Garriga-Alonso, A. Catastrophic Goodhart: Regularizing RLHF with KL Divergence Does Not Mitigate Heavy-Tailed Reward Misspecification. NeurIPS 2024. arXiv:2407.14503. ✓ [arXiv 註]
- Laidlaw, C., Singhal, S., & Dragan, A. Correlated Proxies: A New Definition and Improved Mitigation for Reward Hacking. ICLR 2025. arXiv:2403.03185. ✓ [arXiv 註]
- Jena, R., et al. Elucidating Optimal Reward-Diversity Tradeoffs in Text-to-Image Diffusion Models. WACV 2025. arXiv:2409.06493. ✓ [S2]
- Uehara, M., et al. Bridging Model-Based Optimization and Generative Modeling via Conservative Fine-Tuning of Diffusion Models (BRAID). arXiv:2405.19673, 2024. ✓
- Kim, S., Kim, M., & Park, D. Test-time Alignment of Diffusion Models without Reward Over-optimization (DAS). ICLR 2025. arXiv:2501.05803. ✓ [arXiv 註]
- Wang, Y., et al. Pref-GRPO: Pairwise Preference Reward-based GRPO for Stable Text-to-Image Reinforcement Learning. arXiv:2508.20751, 2025. ✓
- Qi, X., et al. Safety Alignment Should Be Made More Than Just a Few Tokens Deep. ICLR 2025. arXiv:2406.05946. ✓ [S2]
- Lin, B. Y., et al. The Unlocking Spell on Base LLMs: Rethinking Alignment via In-Context Learning (URIAL). arXiv:2312.01552, 2023. ✓
- Meng, H., et al. Sparse but Critical: A Token-Level Analysis of Distributional Shifts in RLVR Fine-Tuning of LLMs. ICLR 2026. arXiv:2603.22446. ✓ [arXiv 註]

### 8.5 Trust region、約束 RL 與最佳化器

- Kakade, S. M. A Natural Policy Gradient. NeurIPS 14, 2001. ✓ [NeurIPS 頁]
- Kakade, S., & Langford, J. Approximately Optimal Approximate Reinforcement Learning. ICML 2002, pp. 267–274. ✓(書目頁)
- Schulman, J., et al. Trust Region Policy Optimization. ICML 2015. arXiv:1502.05477. ✓ [arXiv 註]
- Schulman, J., et al. Proximal Policy Optimization Algorithms. arXiv:1707.06347, 2017. ✓
- Ziegler, D. M., et al. Fine-Tuning Language Models from Human Preferences. arXiv:1909.08593, 2019. ✓
- Engstrom, L., et al. Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO. ICLR 2020. arXiv:2005.12729. ✓ [arXiv 註]
- Otto, F., et al. Differentiable Trust Region Layers for Deep Reinforcement Learning. ICLR 2021. arXiv:2101.09207. ✓ [arXiv 註]
- Tomar, M., et al. Mirror Descent Policy Optimization. arXiv:2005.09814, 2020. ✓
- Altman, E. Constrained Markov Decision Processes. Chapman & Hall/CRC, 1999. DOI:10.1201/9781315140223(Crossref 顯示的是再版日期)。✓(Crossref)
- Achiam, J., et al. Constrained Policy Optimization. ICML 2017. arXiv:1705.10528. ✓ [arXiv 註]
- Tessler, C., Mankowitz, D. J., & Mannor, S. Reward Constrained Policy Optimization. ICLR 2019. arXiv:1805.11074. ✓ [arXiv 註]
- Stooke, A., Achiam, J., & Abbeel, P. Responsive Safety in Reinforcement Learning by PID Lagrangian Methods. ICML 2020. arXiv:2007.03964. ✓ [arXiv 註]
- Sohrabi, M., et al. On PI Controllers for Updating Lagrange Multipliers in Constrained Optimization (νPI). ICML 2024. arXiv:2406.04558. ✓ [arXiv 註]
- Chen, W., et al. Adaptive Primal-Dual Method for Safe Reinforcement Learning. arXiv:2402.00355, 2024. ✓
- Chow, Y., Ghavamzadeh, M., Janson, L., & Pavone, M. Risk-Constrained Reinforcement Learning with Percentile Risk Criteria. JMLR 18:1–51, 2018. ✓ [JMLR]
- Rockafellar, R. T., & Uryasev, S. Optimization of Conditional Value-at-Risk. Journal of Risk 2:21–41, 2000. DOI:10.21314/JOR.2000.038. ✓(Crossref)
- Li, T., et al. Tilted Empirical Risk Minimization (TERM). ICLR 2021. arXiv:2007.01162. ✓ [arXiv 註]
- Le, C., Norato, J., Bruns, T., Ha, C., & Tortorelli, D. Stress-Based Topology Optimization for Continua. Structural and Multidisciplinary Optimization 41:605–620, 2010. DOI:10.1007/s00158-009-0440-y. ✓(Crossref)
- Li, Y., et al. Trust Region Masking for Long-Horizon LLM Reinforcement Learning. arXiv:2512.23075, 2025. ✓
- Becker, P., et al. TROLL: Trust Regions improve Reinforcement Learning for Large Language Models. ICLR 2026. arXiv:2510.03817. ✓ [arXiv 註]
- Zheng, C., et al. Group Sequence Policy Optimization (GSPO). arXiv:2507.18071, 2025. ✓
- Huang, C., et al. Token-weighted Direct Preference Optimization with Attention (TwDPO). EMNLP 2026. arXiv:2605.21883. ✓ [S2]
- Christopoulou, F., et al. SparsePO: Controlling Preference Alignment of LLMs via Sparse Token Masks. EMNLP 2025. arXiv:2410.05102. ✓ [arXiv 註]
- Cui, G., et al. The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models(含 KL-Cov). arXiv:2505.22617, 2025. ✓
- Kingma, D. P., & Ba, J. Adam: A Method for Stochastic Optimization. ICLR 2015. arXiv:1412.6980. ✓ [arXiv 註]
- Loshchilov, I., & Hutter, F. Decoupled Weight Decay Regularization (AdamW). ICLR 2019. arXiv:1711.05101. ✓ [arXiv 註]
- Reddi, S. J., Kale, S., & Kumar, S. On the Convergence of Adam and Beyond. ICLR 2018. arXiv:1904.09237. ✓ [arXiv 註]
- Bai, Z., et al. Adaptive Preconditioners Trigger Loss Spikes in Adam. ICML 2026(PMLR 306). arXiv:2506.04805. ✓ [PMLR]
- Molybog, I., et al. A Theory on Adam Instability in Large-Scale Machine Learning. arXiv:2304.09871, 2023. ✓
- Wortsman, M., et al. Small-scale Proxies for Large-scale Transformer Training Instabilities. ICLR 2024. arXiv:2309.14322. ✓ [S2]
- Takase, S., et al. Spike No More: Stabilizing the Pre-training of Large Language Models. COLM 2025. arXiv:2312.16903. ✓ [arXiv 註]
- Tukey, J. W. One Degree of Freedom for Non-Additivity. Biometrics 5, 1949(起始頁 232). DOI:10.2307/3001938. ✓(Crossref)
- Gower, J. C. Some Distance Properties of Latent Root and Vector Methods Used in Multivariate Analysis. Biometrika 53:325–338, 1966. DOI:10.1093/biomet/53.3-4.325. ✓(Crossref)
- Lavenberg, S. S., & Welch, P. D. A Perspective on the Use of Control Variables to Increase the Efficiency of Monte Carlo Simulations. Management Science 27(3):322–335, 1981. DOI:10.1287/mnsc.27.3.322. ✓(Crossref)
- Glynn, P. W., & Szechtman, R. Some New Perspectives on the Method of Control Variates. In Monte Carlo and Quasi-Monte Carlo Methods 2000, pp. 27–49, Springer, 2002. DOI:10.1007/978-3-642-56046-0_3. ✓(Crossref)
- Wang, W., & Lu, C. Projection onto the Capped Simplex. arXiv:1503.01002, 2015. ✓

### 8.6 評估指標

- Kilgour, K., et al. Fréchet Audio Distance: A Metric for Evaluating Music Enhancement Algorithms. arXiv:1812.08466, 2018. ✓
- Gui, A., et al. Adapting Frechet Audio Distance for Generative Music Evaluation. ICASSP 2024. arXiv:2311.01616. ✓ [S2];工具 github.com/microsoft/fadtk。
- Chong, M. J., & Forsyth, D. Effectively Unbiased FID and Inception Score and Where to Find Them. CVPR 2020. arXiv:1911.07023. ✓ [arXiv 註]
- Bińkowski, M., et al. Demystifying MMD GANs (KID). ICLR 2018. arXiv:1801.01401. ✓ [arXiv 註]
- Jayasumana, S., et al. Rethinking FID: Towards a Better Evaluation Metric for Image Generation (CMMD). CVPR 2024. arXiv:2401.09603. ✓ [S2]
- Tailleur, M., et al. Correlation of Fréchet Audio Distance With Human Perception of Environmental Audio Is Embedding Dependant. arXiv:2403.17508, 2024. ✓
- Aristorenas, A. J. Finite-Corpus Bias in Extrapolated Fréchet Audio Distance. arXiv:2612.00226, 2026. ✓
- Chen, Z., et al. Sample-Optimal Estimation of the Fréchet Inception Distance. arXiv:2610.07114, 2026. ✓
- Hershey, S., et al. CNN Architectures for Large-Scale Audio Classification (VGGish). ICASSP 2017. arXiv:1609.09430. ✓ [arXiv 註]
- Wu, Y., et al. Large-scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation (LAION-CLAP). ICASSP 2023. arXiv:2211.06687. ✓ [S2]
- Elizalde, B., et al. CLAP: Learning Audio Concepts From Natural Language Supervision (MS-CLAP). arXiv:2206.04769, 2022. ✓
- Huang, Q., et al. MuLan: A Joint Embedding of Music Audio and Natural Language. ISMIR 2022. arXiv:2208.12415. ✓ [arXiv 註]
- Zhu, H., et al. MuQ: Self-Supervised Music Representation Learning with Mel Residual Vector Quantization(含 MuQ-MuLan). IEEE/ACM TASLP 33, 2025. arXiv:2501.01108. ✓ [S2]
- Li, Y., et al. MERT: Acoustic Music Understanding Model with Large-Scale Self-supervised Training. ICLR 2024. arXiv:2306.00107. ✓ [arXiv 註]
- Tjandra, A., et al. Meta Audiobox Aesthetics: Unified Automatic Quality Assessment for Speech, Music, and Sound. arXiv:2502.05139, 2025;github.com/facebookresearch/audiobox-aesthetics。✓
- Koutini, K., et al. Efficient Training of Audio Transformers with Patchout (PaSST). Interspeech 2022. arXiv:2110.05069. ✓ [S2]
- Evans, Z., et al. Stable Audio Open. ICASSP 2025. arXiv:2407.14358. ✓ [S2]
- Liu, H., et al. AudioLDM 2: Learning Holistic Audio Generation with Self-supervised Pretraining. IEEE/ACM TASLP. arXiv:2308.05734. ✓ [arXiv 註]
- Lee, W.-J., et al. MQAScore: Fine-Grained Text-Music Alignment Evaluation via Large Audio Language Model. arXiv:2610.31083, 2026(投稿 ICASSP 2027 中). ✓ [arXiv 註]
- Deshmukh, S., et al. PAM: Prompting Audio-Language Models for Audio Quality Assessment. Interspeech 2024. arXiv:2402.00282. ✓ [S2]
- Zhang, H., et al. From Aesthetics to Human Preferences: Comparative Perspectives of Evaluating Text-to-Music Systems. MLSP 2025. arXiv:2504.21815. ✓ [S2]

---

## 9. 查證紀錄與限制

### 9.1 核對方式(2026-12-15)

**書目:**
- arXiv 的編號、標題、作者、首版日期與 comment,用 arXiv API 批次查詢,共 174 筆,全部存在。
- DOI 用 Crossref 查,Zenodo 預印本用 DataCite 查。
- ICML 2026 的 Bai et al. 以 PMLR 頁面確認;JMLR 與 NeurIPS 2001 以官方頁面確認;Kakade & Langford 2002 以書目頁確認。
- venue 優先採 arXiv comment / journal_ref,其次採 Semantic Scholar 的出版紀錄。兩者都沒有的,只引 arXiv 版本。

**檢索:**
- 2026-12-15 新增的查詢:Adam loss spike 與 preconditioner;MQAScore;lookahead reward guidance;MusicGen 的 RLHF 與 DPO;Lagrange 乘子過衝與 Adam 二階動差的交互作用。
- 其餘內容層級的檢索在 2026-12-13 至 12-14 完成,只用論文標題與技術名詞作查詢。

### 9.2 本次未找到的項目

以下都只代表在檢索範圍內沒有找到,不是確定不存在:
- 專門對 MusicGen 做 RLHF 的論文;
- MuQ-MuLan 與人類偏好的一致性研究;
- 音樂 RM 對自然淡出的系統性懲罰的報告;
- 擴散 / flow RL 中,對輸出時間位置的 reference 偏離做峰值敏感聚合的 trust region;
- 「Lagrangian 過衝 → primal Adam 二階動差灌大 → 凍結」的分析。

一份先前紀錄中引用的 RAM / RVM 方法,在獨立檢索中找不到論文頁,所以本文不引用。

### 9.3 限制

1. **書目核對 ≠ 內容核對。** 標 (部) 的敘述來自先前的部分全文閱讀,本次沒有逐式重讀;標 (摘) 的只讀到摘要。正式投稿前,最接近的七篇(MORPH、Rubric-T2M、When-FG、LoCA、SpatialFlow-GRPO、SCANNER、TwDPO)必須讀全文並核對式號。
2. **很多文獻尚未經同儕審查。** 大量 2026 年的工作是預印本。MORPH 是單一作者的 Zenodo 預印本,沒有程式碼,本文無法查證其實驗細節。
3. **Semantic Scholar 的 venue 紀錄可能有誤。** 標 [S2] 的 venue 沒有逐一以會議論文集確認。
4. **檢索範圍有限。** 沒有系統性檢索中文文獻、2026 年 12 月中以後的預印本、各會議 workshop,以及未論文化的開源實作。RLinf 是偶然在程式碼層級找到的,類似的實作可能還有。
5. **本專案的數字以其他章節為準。** 本文引用的數字(PQ −0.27、9.7 倍、78%、5.4 SD、+0.52、15 → 138、83%)取自本里程碑報告的其他章節。單一 seed 的結果已在 §7.2 註明。
