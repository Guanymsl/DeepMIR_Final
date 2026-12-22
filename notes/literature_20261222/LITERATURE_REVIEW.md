# 文獻回顧與新穎性分析:文字轉音樂擴散模型 RL 微調中的 Reward Hacking

日期:2026-12-22 ・ 參考文獻檔:`references.bib`(同目錄,只收已驗證條目)

---

## 0. 結論先行

- **驗證結果**:122 個來源已驗證(109 篇 arXiv 論文 + 13 個官方程式庫),11 個線索未能驗證(見 §6),本文不依賴它們。
- **兩個程式碼層級發現(直接影響本專案的解讀)**
  1. **DiffusionNFT 的論文沒有參考項,官方程式碼有。** 論文方法段(§3)找不到任何 KL 或參考模型項(全文 HTML 搜尋 "KL" 為 0 筆)。官方程式碼 `NVlabs/DiffusionNFT` 在損失中加了 `train.beta * mean‖v_θ − v_ref‖²`,其中 `v_ref` 是關閉 LoRA 後的基礎模型預測。程式註解稱為 "kl ratio",預設 `train.beta = 1e-4`,SD3 設定也是 1e-4 [code_diffusionnft]。因此本專案的 c_ref = 1e-4 就是官方預設值,而論文從未報告這個係數的敏感度。
  2. **DDPO 的官方設定把每次更新限制得很緊。** 比例裁切範圍是 1e-4:論文說明這遠小於一般 RL 任務,官方 `config/base.py` 的 `train.clip_range = 1e-4` 也一致 [black2023ddpo; code_ddpo]。這是「DDPO 幾乎不動」的頭號機制候選,應先檢查專案實作是否沿用此值,再做其他解釋。
- **最可辯護的新穎貢獻**(§4):
  1. 頻譜「變暗」型 reward hacking 的系統性刻畫:RM 對濾波、EQ、增益的劑量反應(離線)能否預測線上 RL 的漂移方向。
  2. 多 RM ensemble 的「共同偏差」審計,加上 mean/min 失效條件。
  3. DiffusionNFT 參考項係數的相變邊界,並把 AdamW 的實際更新量與梯度分開量測。
  4. v1 與 1.5 的耐受性比較;因混淆因素多,定位為產生假說的研究。
  5. 以聲學特徵做 hacking 預警,並跨 run、跨 seed 驗證提前量。
- **先行研究已回答、可省略或降級的 GPU 實驗**(§5):
  - 「mean 與 min 何者較保守」:Coste et al.、Eisenstein et al. 已回答,只需在既有 arm 上檢查。
  - 「拿掉 NFT 負分支會不會崩」「η(soft update)是否在速度與穩定之間取捨」:DiffusionNFT 論文已做。
  - 「FAD 對樣本數、嵌入敏感」:Gui et al.、KAD 已回答,改用 FAD∞ 或 KAD 的 CPU 計算即可。
  - 「單一學習型品質指標被最佳化後,未被最佳化的指標也上升但人耳無感」:語音領域已多次證實,音樂只需人評確認,不必專為此開新訓練。

---

## 1. 範圍與驗證方法

- **書目驗證**:用 arXiv 官方 API 批次取得每篇的標題、完整作者、v1 日期、comment 與 journal_ref 欄位(2026-12-22 擷取)。113 筆全部存在且標題吻合,其中 109 筆收進 bib。
- **主張驗證**:每個被引用的主張至少對照摘要。下列論文另讀全文(arXiv HTML 或 ar5iv)確認細節:
  - Gao et al.、DDPO、DiffusionNFT、Flow-GRPO、DRAGON;
  - ACE-Step v1 與 v1.5、Rubric-Based Optimization;
  - Hong et al.(T2I reward hacking)、FAD 原論文、Gui et al.、MAD/MusicPrefs;
  - Coste et al.、Ziegler et al.、InstructGPT、Manheim & Garrabrant。
- **程式碼驗證**:用 GitHub API 確認 13 個官方程式庫存在與描述;並直接讀取 `ddpo-pytorch/config/base.py`,以及 `DiffusionNFT/config/*.py` 和 `scripts/train_nft_sd3.py`。
- **出處(venue)**:只在 arXiv metadata、官方 repo 描述或會議頁面(PMLR、CVF、ISCA)明載時才寫。其他一律標「arXiv」。DBLP、OpenReview、Semantic Scholar 對自動查詢啟動了機器人驗證或限流,本文沒有繞過。
- **證據標記**:〔摘〕=摘要層級;〔全〕=全文確認;〔碼〕=官方程式碼確認;〔推〕=本文自行的標準推導(非文獻主張)。
- **引用規範**:以轉述為主,每個來源最多一句不到 15 字的引文;所有數字皆來自上述已讀內容。

---

## 2. 文獻回顧

### 2.1 擴散模型的 RL 微調

現有方法可分五族:
- **反向鏈上的 policy gradient**:DDPO、DPOK、Flow-GRPO、DanceGRPO。
- **可微 reward 反傳**:ReFL、DRaFT、AlignProp。
- **偏好、DPO 類**:Diffusion-DPO、D3PO。
- **前向過程或監督式**:DiffusionNFT、PRDP、CRD、DDRL。
- **隨機最優控制或熵正則**:Uehara et al.、Adjoint Matching;另有不訓練的 test-time 方法 DAS。

| 文獻 | 年/出處 | 本文使用的主張 |
|---|---|---|
| Training Diffusion Models with Reinforcement Learning [black2023ddpo] | 2023, arXiv | 〔全〕把去噪視為多步 MDP。主方法不加 KL,並提到 KL 可能約等於 early stopping。PPO 式比例裁切 1e-4。觀察到兩種 reward exploitation:最佳化 incompressibility 時退化成高頻雜訊;LLaVA 對齊 reward 被「把數字寫成字」的 typographic attack 欺騙。〔碼〕官方設定 `clip_range=1e-4`、`adv_clip_max=5`、`lr=3e-4` |
| DPOK [fan2023dpok] | NeurIPS 2023 | 〔摘〕線上 policy gradient 加 KL 正則,並分析 KL 在 RL 與監督微調中的作用 |
| DiffusionNFT [zheng2025diffusionnft] | ICLR 2026 | 〔全〕在前向過程(flow matching)上訓練。<br>• 隱式正負速度:v⁺=(1−β)v_old+βv_θ,v⁻=(1+β)v_old−βv_θ;損失為 r‖v⁺−v‖²+(1−r)‖v⁻−v‖²。<br>• r 由組內中心化、正規化、裁切後的 reward 映射到 [0,1]。<br>• 取樣策略用 EMA 式 soft update:η=0 起步快但易不穩、崩潰;η→1 穩但太慢。<br>• 拿掉負損失後 reward 幾乎立刻崩潰;反向時間權重 w(t)=1−t 也會崩。<br>• 論文正文沒有 KL 項 |
| DiffusionNFT 官方碼 [code_diffusionnft] | GitHub | 〔碼〕`loss += train.beta * mean((v_θ − v_ref)²)`,v_ref 為關閉 LoRA 的基礎模型,預設 `train.beta=1e-4`。評估用 EMA,decay 0.9。取樣策略的 decay 排程有兩種:min(0.001·i, 0.5),以及前 75 步為 0、之後以 0.0075 上升至 0.999 |
| NFT: Bridging Supervised Learning and RL in Math Reasoning [chen2025nft] | 2025, arXiv | 〔摘〕NFT 原型(LLM);嚴格 on-policy 時 NFT 與 GRPO 等價 |
| ImageReward / ReFL [xu2023imagereward] | 2023, arXiv | 〔摘〕通用 T2I 偏好 RM 與直接 reward 微調 ReFL |
| DRaFT [clark2024draft] | ICLR 2024 | 〔摘〕把可微 reward 梯度反傳過整個取樣鏈;另有只截斷到最後 K 步的變體 |
| AlignProp [prabhudesai2023alignprop] | 2023, arXiv | 〔摘〕reward 反傳,搭配 LoRA 與 gradient checkpointing |
| Diffusion-DPO [wallace2024diffusiondpo] | CVPR 2024 | 〔摘〕以 ELBO 改寫 DPO,用於擴散模型 |
| D3PO [yang2024d3po] | CVPR 2024 | 〔摘〕不訓練 RM 的 DPO 式擴散微調 |
| Aligning Text-to-Image Models using Human Feedback [lee2023aligning] | 2023, arXiv | 〔摘〕以 reward 加權似然做對齊;強調對齊與保真度之間的取捨 |
| Flow-GRPO [liu2025flowgrpo; code_flowgrpo] | NeurIPS 2025 | 〔全〕ODE 轉 SDE 以進行線上 RL。作者主張 KL 在經驗上不等於 early stopping:加 KL 可在較長訓練後達到無 KL 的高 reward 並保住畫質。無 KL 時,PickScore 任務主要退化為多樣性崩潰;GenEval 與 OCR 任務則畫質下降 |
| DanceGRPO [xue2025dancegrpo] | 2025, arXiv | 〔摘〕把 GRPO 用於多個擴散與 rectified-flow 骨幹 |
| PRDP [deng2024prdp] | CVPR 2024 | 〔摘〕把 reward 差回歸作為監督目標,做大規模穩定微調 |
| Rethinking the Design Space of RL for Diffusion Models [choi2026designspace] | 2026, arXiv | 〔摘〕在三個設計因素中,似然估計方式的影響大於 policy-gradient 損失形式;只用最終樣本的 ELBO 估計最關鍵 |
| GRPO-Guard [wang2025grpoguard] | 2025, arXiv | 〔摘〕重要性比例分布左移,且各時間步方差不一,使 PPO 裁切擋不住正 advantage 的過度更新,形成「隱性過度最佳化」 |
| Centered Reward Distillation [zhu2026crd] | 2026, arXiv | 〔摘〕前向過程方法收斂快,但會分布漂移並導致 hacking。提出三招:讓取樣器與移動中的參考脫鉤、錨定到 CFG 預訓練模型、reward 自適應的 KL 強度 |
| Data-regularized RL for Diffusion Models at Scale (DDRL) [ye2025ddrl] | 2025, arXiv | 〔摘〕以前向 KL 錨定到離線資料分布,實作上等於「reward 最大化+diffusion loss」。作者把 hacking 歸因於現有正則提供的懲罰不可靠 |
| Entropy-regularized control [uehara2024entropy]、Adjoint Matching [domingoenrich2024adjoint]、Tutorial [uehara2024tutorial] | 2024, arXiv | 〔摘〕KL/熵正則的目標分布與 SOC 觀點;Adjoint Matching 證明微調時必須使用 memoryless 噪聲排程 |
| DAS [kim2025das] | ICLR 2025 | 〔摘〕用 SMC 做 test-time 對齊,宣稱避免 reward 過度最佳化並保留多樣性 |
| Survey [lamba2025survey]、GRPO survey [liu2026grposurvey] | 2025/2026, arXiv | 〔摘〕擴散對齊與 Flow-GRPO 後續工作的綜述;後者含 hacking 緩解與音訊應用 |

### 2.2 Reward overoptimization 與 hacking

**一般理論與實證**

| 文獻 | 年/出處 | 本文使用的主張 |
|---|---|---|
| Scaling Laws for Reward Model Overoptimization [gao2023scaling] | ICML 2023 | 〔全〕以 d=√KL 為橫軸,gold reward 的函數形式為:best-of-n 是 d(α−βd),RL 是 d(α−β·log d)。<br>• KL 懲罰不改善 gold 對 KL 的前緣,效果像 early stopping;作者提醒此結論可能對超參數敏感。<br>• 較大的 policy 從 RM 最佳化中獲益較少,但不會更嚴重地過度最佳化。<br>• RM 越大,β 越小,也越耐最佳化 |
| Categorizing Variants of Goodhart's Law [manheim2018goodhart] | 2018, arXiv | 〔全〕四種機制:regressional、extremal、causal、adversarial |
| Defining and Characterizing Reward Hacking [skalse2022defining] | 2022, arXiv | 〔摘〕對所有隨機策略而言,兩個 reward「不可被 hack」幾乎只在其一為常數時成立 |
| The Effects of Reward Misspecification [pan2022effects] | ICLR 2022 | 〔摘〕能力越強越會利用錯誤設定的 reward;存在相變(能力門檻後 true reward 驟降);提出異常偵測基準 |
| Goodhart's Law in RL [karwowski2023goodhart] | 2023, arXiv | 〔摘〕MDP 中 Goodhart 現象的幾何解釋;可證明的最優 early stopping;最大化最壞情況 reward 的訓練法 |
| Correlated Proxies [laidlaw2025correlated] | ICLR 2025 | 〔摘〕以「參考策略下 proxy 與 true 的相關性在最佳化後瓦解」定義 hacking;理論上正則化到參考策略有效,且佔用度量的 χ² 散度優於動作層級的 KL |
| Catastrophic Goodhart [kwa2024catastrophic] | NeurIPS 2024 | 〔摘〕reward 誤差為重尾時,KL 正則無法阻止「高 reward、零效用」的策略 |
| DAA overoptimization [rafailov2024scaling] | NeurIPS 2024 | 〔摘〕不用 RM 的 DPO 類方法同樣會過度最佳化 |
| Concrete Problems [amodei2016concrete]、Survey [wang2026rhsurvey] | 2016/2026, arXiv | 〔摘〕問題定義與大模型 hacking 機制綜述 |

**擴散與生成模型中的 hacking**

| 文獻 | 年/出處 | 本文使用的主張 |
|---|---|---|
| TDPO-R [zhang2024tdpor] | ICML 2024 | 〔摘〕擴散模型的 reward 過度最佳化;從時間歸納偏差與 primacy bias 切入 |
| Elucidating Reward-Diversity Tradeoffs [jena2024rewarddiversity] | 2024, arXiv | 〔摘〕宣稱 reward hacking 不可避免;指出 KL 與 LoRA scaling 對擴散模型的限制 |
| Understanding Reward Hacking in T2I RL [hong2026understanding] | 2026, arXiv | 〔全〕注意基礎模型是自回歸的 Janus-Pro,不是擴散模型。HPS 推向過飽和色彩;各種 reward 共同的失效模式是結構性 artifact。HPS+GDino 合用只部分緩解,原因是各自的偏差仍在。提出 VLM artifact reward 作為正則 |
| Taming Preference Mode Collapse (D²-Align) [chen2026d2align] | CVPR 2026 | 〔摘〕偏好模式崩潰的例子包括單一風格、普遍過曝。作者假設其成因是沿 RM 內在偏差方向的過度最佳化,並在 RM 嵌入空間學習方向修正 |
| Reward Sharpness-Aware Fine-Tuning [kim2026rsaft] | CVPR 2026 | 〔摘〕hacking 源於 RM 對輸入的梯度不穩健(landscape 尖銳),改用平坦化後的 reward 梯度 |
| GARDO [he2025gardo] | 2025, arXiv | 〔摘〕hacking 表現為品質下降與多樣性崩潰。只對高不確定樣本(ensemble 分歧大者)施加正則,並定期更新參考模型 |
| AdaScope [yan2026adascope] | CVPR 2026 | 〔摘〕後期 RL 的 reward 增益飽和,繼續訓練會過擬合局部細節、加劇 hacking;建議在增益飽和時動態停止 |
| HRF [barcelo2024hrf] | 2024, arXiv | 〔摘〕DDPO 微調的模式崩潰;依時間步做滑動視窗正則 |
| BRAID [uehara2024braid] | 2024, arXiv | 〔摘〕在離線資料分布外加懲罰的保守 reward |

**音訊與音樂中的對應現象**

| 文獻 | 年/出處 | 本文使用的主張 |
|---|---|---|
| The PESQetarian [deoliveira2024pesqetarian] | Interspeech 2024 | 〔摘〕針對 PESQ 最佳化的增強模型得到 3.82 PESQ,聽感卻很差 |
| MOSmaxxing [klement2026mosmaxxing] | 2026, arXiv | 〔摘〕9 個 MOS 預測器都可被 40 dB 局部 SNR 以內的擾動抬高。攻擊某個 SSL 預測器,會連帶抬高共用同一 SSL checkpoint 的 held-out 預測器。單一或五個預測器聯合最佳化都抬高了分數,人耳卻無顯著改善 |
| Improving Predicted MOS, Not Perceived Quality [ochiai2026predictedmos] | 2026, arXiv | 〔摘〕多預測器 test-time 最佳化後,被最佳化的分數上升,未被最佳化的分數不升,MUSHRA 無改善 |
| How Hackable Is Your Speech Quality Metric? [alavi2026hackable] | 2026, arXiv | 〔摘〕量測 hackability 須扣除處理鏈本身造成的偏移,並取多個攻擊者的最壞情況;各預測器的可 hack 比例差異很大 |
| Attacking UTMOS [huang2026attackutmos] | SLT 2026 | 〔摘〕存在「分數不變、聽感變差」的有效攻擊 |
| The Limits of Reference-Free Speech Quality Metrics [asonitis2026limits] | 2026, arXiv | 〔摘〕以單一指標做 policy optimization 會引發 hacking,held-out judge 與人評都變差;多信號複合 reward 較能抵抗 |
| DRAGON [bai2025dragon] | TMLR 2025 | 〔全〕Presto 擴散模型,44.1 kHz。直接最大化美學預測器會有一定程度過擬合:預測美學勝率 85.2%,人評勝率只有 60.2%。CLAP 與人類美學只有弱正相關(PLCC 0.194)。單獨最佳化 Vendi 會扭曲生成並傷害美學 |
| SMART [jonason2025smart] | 2025, arXiv | 〔摘〕以 Audiobox Aesthetics 為 reward,用 GRPO 微調符號音樂模型:多個低階特徵改變,小型聽測平均分上升;過度最佳化使多樣性劇降 |
| GAPT [wu2025gapt] | 2025, arXiv | 〔摘〕伴奏 RL 中,hacking 表現為多樣性崩潰;以對抗判別器緩解 |
| Rubric-Based Optimization for TTM [wang2026rubric] | 2026, arXiv | 〔全〕這是與本專案最接近的前作。<br>• 設定:DiffusionNFT on ACE-Step v1(3.5B),LoRA r32,lr 3e-4,EMA,MusicCaps 30 秒片段,125 次更新;另加 KL 項,權重 1e-3。<br>• 結果:CLAP、SongEval、Audiobox 三者同時改善;聽測中訓練後模型在 36/52 個判斷勝出。<br>• 在 MusicGen-small 上用單一評估器做 DPO 會出現跨指標取捨。<br>• 沒有頻譜、響度或 FAD 分析 |

### 2.3 Reward model ensemble 與穩健 reward

| 文獻 | 年/出處 | 本文使用的主張 |
|---|---|---|
| Reward Model Ensembles Help Mitigate Overoptimization [coste2024ensembles] | ICLR 2024 | 〔全〕兩種保守目標:WCO = min_i R_i;UWO = 平均 − λ·成員間方差。<br>• 平均不保守:只要一個成員高估就可被利用。<br>• 實驗中只有 mean 在 BoN+25% 標註噪聲時出現過度最佳化;ensemble 加上小 KL 可在 PPO 中無代價地防止過度最佳化 |
| Helping or Herding? [eisenstein2024herding] | COLM 2024 | 〔摘〕RM 欠定(underspecified):用不同 pretrain seed 組成的 ensemble 優於只改 fine-tune seed 的 ensemble。但所有成員共有的錯誤模式無法靠 ensemble 消除 |
| WARM [rame2024warm] | ICML 2024 | 〔摘〕權重平均 RM 在分布漂移下更可靠 |
| UP-RLHF [zhai2023uprlhf] | 2023, arXiv | 〔摘〕指出 KL 的弱點;以多樣化 LoRA RM ensemble 的不確定性做懲罰 |
| Confronting RM Overoptimization with Constrained RLHF [moskovitz2023constrained] | 2023, arXiv | 〔摘〕複合 RM 中,成員之間的相關性會顯著移動「過度最佳化點」的位置;以 Lagrange 乘子學習動態權重,讓每個 RM 停在有效範圍內 |
| Pareto-Guided OT [ba2026pgot] | ICML 2026 | 〔摘〕各 reward 上界不同時,對統一全域目標做最佳化本身就可能誘發 hacking;提出 JDR/JCR 指標量化協同與 hacking |
| CaPO [lee2025capo]、Parrot [lee2024parrot]、Explicit Critic Guidance [liang2026critic] | CVPR 2025 / 2024 / 2026 | 〔摘〕多 reward 校準、Pareto 選樣;互補 reward 聯合訓練可緩解 hacking |
| InfoRM [miao2024inform] | NeurIPS 2024 | 〔摘〕RM 的資訊瓶頸潛空間中,離群點與過度最佳化相關,可作為偵測器(CSI) |

### 2.4 對抗 hacking 的約束與正則最佳化

| 類別 | 文獻 | 本文使用的主張 |
|---|---|---|
| 信任域 | TRPO [schulman2015trpo](ICML 2015)、PPO [schulman2017ppo] | 〔摘〕信任域與裁切代理目標 |
| 固定或自適應 KL | Ziegler et al. [ziegler2019finetuning] | 〔全〕對數空間比例控制器。e_t = clip((KL−KL_target)/KL_target, ±0.2),β_{t+1} = β_t(1+0.1·e_t) |
| KL 的極限 | Gao et al.;Kwa et al.;Jena et al.;Zhai et al.;Flow-GRPO | 見上。對「KL 是否等於 early stopping」,LLM(Gao)與擴散(Flow-GRPO)兩方結論不同,視為未定論 |
| 佔用度量正則 | Laidlaw et al. | 〔摘〕χ² 佔用度量正則優於動作 KL |
| 移動參考與重置 | TR-DPO [gorbatovski2024trdpo]、WARP [rame2024warp]、Elastic Reset [noukhovitch2023elastic](NeurIPS 2023)、GARDO、CRD | 〔摘〕動態更新參考策略、以 EMA 作為 KL 錨點,或定期重置到 EMA |
| 資料正則 | InstructGPT PPO-ptx [ouyang2022instructgpt]、DLPO [chen2024dlpo; chen2025dlpointerspeech]、DDRL | 〔全/摘〕把預訓練或擴散損失混入 RL 目標以減少 alignment tax 或 hacking。DLPO 是 TTS 擴散模型上的直接音訊先例(以 UTMOS 為 reward) |
| Primal-dual / 約束 RL | CPO [achiam2017cpo]、RCPO [tessler2019rcpo]、PID Lagrangian [stooke2020pid]、Safe RLHF [dai2023saferlhf]、Moskovitz et al. | 〔摘〕Stooke et al. 指出傳統乘子更新等同積分控制,會振盪與超調 |
| 擴散的約束對齊 | Khalafi et al. 2025 [khalafi2025constrained](NeurIPS 2025)、2024 [khalafi2024dual] | 〔摘〕把 reward 當約束、要求貼近預訓練模型,以 Lagrangian primal-dual 求解,並給出解的刻畫。這是本專案 primal-dual 方向最接近的前作 |
| 梯度衝突與平衡 | PCGrad [yu2020pcgrad]、CAGrad [liu2021cagrad]、MGDA-UB [sener2018mgda]、GradNorm [chen2018gradnorm] | 〔摘〕投影、衝突規避、Pareto 穩定點、梯度幅度平衡 |
| 多目標與權重插值 | Rewarded soups [rame2023rewardedsoups]、Parrot、CaPO、PG-OT | 〔摘〕以權重插值或 Pareto 選擇取得取捨前緣 |
| 修正 RM 本身 | BRAID、RSA-FT、D²-Align、artifact reward [hong2026understanding]、GAPT | 〔摘〕保守 reward、平坦化梯度、方向修正、外加 artifact 判別 |

### 2.5 以偏好或 RL 訓練的音樂與音訊生成

| 文獻 | 年/出處 | 本文使用的主張 |
|---|---|---|
| MusicRL [cideron2024musicrl] | 2024, arXiv | 〔摘〕對 MusicLM 做 RLHF,使用 30 萬筆使用者偏好;文字遵循與音質只解釋偏好的一部分 |
| BATON [liao2024baton]、Tango 2 [majumder2024tango2](ACM MM 2024)、TangoFlux [hung2024tangoflux] | 2024 | 〔摘〕text-to-audio 的人類回饋 RM、Diffusion-DPO,以及用 CLAP 排序建立偏好對 |
| Resonate [li2026resonate]、GRPO for DiT TTA [gu2026grpotta] | 2026, arXiv | 〔摘〕線上 GRPO 用於 TTA;reward 包含 CLAP、KL、FAD 組合與 LALM 評分 |
| DRAGON、SMART、GAPT、Rubric TTM | 見 §2.2 | 音樂 RL 中的過擬合與多樣性崩潰證據 |
| MuseCritic [zhuang2026musecritic]、TuneJury [kim2026tunejury] | 2026, arXiv | 〔摘〕開放的歌曲與音樂偏好 RM;可作為 M3 之外的獨立評估器 |
| ACE-Step v1 [gong2025acestep; code_acestep] | 2025, arXiv | 〔全〕Music-DCAE 作用於 mel 頻譜(f8c8,約 10.77 Hz 潛變量),以 Fish Audio 通用聲碼器還原波形;3.5B 線性 DiT(Sana 衍生);mT5-base 文字編碼;訓練時 logit-normal 時間步、shift 3.0;v1 沒有 RL |
| ACE-Step 1.5 [gong2026acestep15; code_acestep15] | 2026, arXiv | 〔全〕約 2B DiT;1D 波形域 VAE(48 kHz 立體聲,64 維,25 Hz)。作者表示 v1.0 的 2D mel 方案有相位損失與高頻瞬態弱。Qwen3-0.6B 做 caption 嵌入;三階段訓練(預訓練、omni-task、高品質 SFT)。對 DiT 套用 DiffusionNFT(論文誤寫為 "DiffusionNTF"),以注意力對齊分數為內在 reward;LM 用 GRPO |

### 2.6 評估器及其已知偏差

| 文獻 | 年/出處 | 本文使用的主張 |
|---|---|---|
| LAION-CLAP [wu2023laionclap; code_laionclap] | 2022, arXiv | 〔摘〕LAION-Audio-630K 與 feature-fusion CLAP |
| MERT [li2024mert; code_mert] | ICLR 2024 | 〔摘〕RVQ-VAE 聲學 teacher 與 CQT 音樂 teacher 的自監督音樂表示 |
| Meta Audiobox Aesthetics [tjandra2025audiobox; code_audiobox] | 2025, arXiv | 〔摘/碼〕無參考、逐項預測四軸:CE(Content Enjoyment)、CU(Content Usefulness)、PC(Production Complexity)、PQ(Production Quality) |
| FAD [kilgour2019fad] | Interspeech 2019 | 〔全〕以 VGGish 嵌入計算。驗證用的人工失真包含低通與高通濾波、雜訊、量化、Griffin-Lim、變速與變調、殘響等;高通濾波下 FAD 幾乎單調上升 |
| Adapting FAD [gui2024adapting; code_fadtk] | 2023, arXiv | 〔全〕FAD 有樣本數偏差,建議外插到 FAD∞。<br>• 嵌入與參考集的選擇關鍵:CLAP 類整體最佳;MERT 第 4 層對音樂性佳、對聲學品質差。<br>• EnCodec 嵌入對失真與低通最敏感。<br>• per-song FAD 可用來抓離群樣本 |
| KAD [chung2025kad; code_kadtk] | 2025, arXiv | 〔摘〕以 MMD 為基礎、不偏、免高斯假設,小樣本收斂快 |
| Correlation of FAD with human perception is embedding dependant [tailleur2024fad] | 2024, arXiv | 〔摘〕環境音上 FAD 與人評的相關高度依賴嵌入;VGGish 的相關低於 0.1 |
| MAD / MusicPrefs [huang2025mad; code_mad] | 2025, arXiv | 〔全〕MusicPrefs 涵蓋 7 個開源系統、2,520 筆成對比較,保真度與音樂性分開判斷。標準 FAD 與人類偏好的相關只有 0.14,MAD 為 0.62。自監督嵌入(MERT 等)比判別式嵌入(VGGish、CLAP)更能一致追蹤人工劣化 |
| From Aesthetics to Human Preferences [zhang2025aesthetics]、Evaluating generative audio systems [vinay2022evaluating](ISMIR 2022) | 2025/2022 | 〔摘〕各 TTM 指標彼此不一致,現有客觀指標不足以描述感知品質 |
| MusicGen 評估協定 [copet2023musicgen] | NeurIPS 2023 | 〔全〕FAD 用 VGGish;KL 以 Koutini et al.(PaSST)在 AudioSet 標籤上的機率計算;另有 CLAP 分數 |
| PaSST [koutini2022passt; code_passt] | Interspeech 2022 | 〔摘〕KL-PaSST 背後的分類器 |
| Genre Bias or Aesthetic Perception? [zhang2026genrebias] | ISMIR 2026 | 〔摘〕SongEval 美學模型以曲風作為捷徑:高估流行樂、低估其他曲風。這是「音樂 RM 的系統性偏差」最直接的已發表證據 |
| Audio Similarity is Unreliable [manocha2022similarity] | Interspeech 2022 | 〔摘〕相似度類指標對人耳聽不出的電平差異也敏感 |
| InvFlowFD [ziv2026invflowfd] | 2026, arXiv | 〔摘〕以 flow matching 反演做無參考音樂品質估計,可偵測多種人工失真 |
| 語音 MOS 預測器可被 hack | 見 §2.2 | 學習型品質預測器在 RL 或最佳化下普遍可被利用 |

**檢索到的空白(負面結果,不是證明)**:本次搜尋沒有找到任何已發表研究測量 Audiobox Aesthetics、CLAP 分數或音樂偏好 RM 對低通截止頻率、EQ 頻譜傾斜、增益的**劑量反應**。最接近的是:
- FAD 原論文與 Gui et al.(針對 FAD 嵌入);
- InvFlowFD(新指標本身的失真偵測);
- 語音 MOS 攻擊研究。

### 2.7 權重 EMA

| 文獻 | 年/出處 | 本文使用的主張 |
|---|---|---|
| EDM2 post-hoc EMA [karras2024edm2; code_edm2] | CVPR 2024 | 〔摘〕訓練結束後再設定 EMA 長度;EMA 長度與架構、訓練時間、guidance 有交互作用 |
| EMA of Weights: Dynamics and Benefits [moralesbrotons2024ema] | TMLR 2024 | 〔摘〕EMA 解與最後一步的解不同;EMA 降噪,形成隱性正則,所需學習率衰減較少 |
| Elastic Reset、WARP | NeurIPS 2023 / arXiv | 〔摘〕EMA 作為重置目標或 KL 錨點,以降低漂移 |
| DiffusionNFT | 論文與程式碼 | 〔全/碼〕EMA 在此有兩種不同角色:一是取樣策略的 soft update(η 排程),二是評估權重(decay 0.9) |
| Rubric TTM | 2026 | 〔全〕在 ACE-Step v1 的 NFT 訓練中使用 adapter 權重 EMA |

〔推〕標準推導(非文獻主張):
- 設 θ̄_t = γθ̄_{t−1} + (1−γ)θ_t。有效記憶長度約 1/(1−γ) 步,初始權重殘留為 γ^t。
- 若原始參數做線性漂移 θ_t = θ_0 + vt,穩態下 EMA 落後 γ/(1−γ) 步。
- 因此 EMA 改變的是「何時」到達,而不是「往哪裡」漂移。若 raw 參數正朝 hacking 方向移動,EMA 只延遲,不改變方向。
- 例:γ=0.9 時落後約 9 步,100 步後初始殘留約 2.7×10⁻⁵。

### 2.8 Hacking 與過度最佳化的早期偵測

| 信號類型 | 文獻 | 主張 |
|---|---|---|
| proxy 與 gold 的發散函數形式 | Gao et al. | 〔全〕gold 分數可寫成 √KL 的函數,而過度最佳化點可由擬合結果預測 |
| 異常策略偵測 | Pan et al. | 〔摘〕相變使監控困難,文中提供異常偵測基準 |
| 可證明的 early stopping | Karwowski et al. | 〔摘〕有後悔界的最優停止法 |
| RM 不確定性與分歧 | Coste et al.(UWO 方差)、Zhai et al.、GARDO | 〔全/摘〕ensemble 方差在 mean 最佳化下上升約 2.5 倍,在 UWO 下只升約 20%;以分歧做 gating |
| RM 潛空間離群 | InfoRM(CSI) | 〔摘〕過度最佳化與潛空間離群相關 |
| 複合 RM 的「代理點」 | Moskovitz et al. | 〔摘〕用無梯度最佳化在單次訓練中找出並逼近有效閾值 |
| 增益飽和即停 | AdaScope | 〔摘〕依結構演化與 reward 增益飽和動態終止 |
| 崩潰指標 | PG-OT(JCR)、D²-Align(DivGenBench) | 〔摘〕量化 hacking 與多樣性崩潰的指標 |

**空白**:沒有找到在音樂或音訊生成中、以聲學特徵(頻譜重心、高頻能量比、rolloff)作為**領先指標**並驗證提前量的研究。

---

## 3. 新穎性分析(逐方向)

風險等級:「不新穎」的風險 低/中/高。

### D1. RM 偏差機制:對濾波、EQ、增益的劑量反應
- **最接近的前作**:
  - FAD 對低通與高通的反應 [kilgour2019fad; gui2024adapting];
  - 語音 MOS 預測器可被 hack,且共用 SSL 的預測器會連帶被抬高 [klement2026mosmaxxing; alavi2026hackable; huang2026attackutmos];
  - 音樂美學模型的曲風捷徑 [zhang2026genrebias];
  - 影像中沿 RM 內在偏差方向的崩潰(過曝)[chen2026d2align];
  - DRAGON 的美學過擬合 [bai2025dragon]。
- **已知**:學習型品質預測器可被利用;FAD 的嵌入對低通有反應;最佳化會沿 RM 偏差方向崩潰(影像)。
- **新的部分**:
  - 對一個音樂偏好 RM(CLAP+MERT+MLP)及 Audiobox CE/PQ,建立受控劑量反應曲線:LPF 與 HPF 截止頻率、頻譜傾斜 EQ、增益與動態範圍。
  - 證明 reward 在破壞品質的低通下反而**單調上升**,也就是偏差的符號錯誤。
  - 用離線斜率預測線上 RL 的漂移方向(頻譜重心軌跡)。
  - 並把 RM 本身的偏差與生成器分布漂移分開:同一失真施加在真實音樂與生成音樂上,比較反應。
- **風險:低~中**。
  - 一般命題「學習型品質指標可被利用」已知,新意在音樂域的機制與方向性。
  - 審稿人可能質疑 M3 未公開、結論無法推廣。對策是同時測公開評估器(Audiobox、LAION-CLAP、TuneJury)。
  - 另一對策是檢查 RM 的訓練資料本身是否編碼了頻寬偏好(見 §5 的 CPU 分析)。

### D2. DDPO 與 DiffusionNFT 的梯度機制
- **最接近的前作**:
  - DiffusionNFT 本身:η 取捨、負分支必要性、時間權重 [zheng2025diffusionnft];
  - NFT 與 GRPO 等價 [chen2025nft];
  - 似然估計主導 [choi2026designspace];
  - 裁切失效 [wang2025grpoguard];
  - 前向過程漂移與 reward 自適應 KL [zhu2026crd];
  - 正則不可靠 [ye2025ddrl];
  - DDPO 裁切 1e-4 [black2023ddpo; code_ddpo]。
- **已知**:前向過程方法收斂快、易漂移;裁切式信任域會限制更新;損失形式不是主因。
- **新的部分**:
  - 在 2–3.5B 音訊 DiT 上分開量測**梯度**與 **AdamW 實際更新**,並分解 reward 分量與參考分量。〔推〕Adam 的更新量對梯度整體縮放近似不變,所以梯度範數比不等於更新比。
  - 把「DDPO 幾乎不動」歸因到可檢驗的因素:比例裁切 1e-4、每步高斯似然估計的 SNR、advantage 裁切、學習率。
  - 給出 NFT 參考項係數 c_ref 的崩潰與穩定邊界。官方預設 1e-4,論文未記錄其敏感度。
- **風險:中**。「NFT 動得快、DDPO 被裁切限制」在定性上可預期;貢獻在量化分解與相變邊界,需要多 seed。

### D3. Backbone 耐受性(v1 vs 1.5)
- **最接近的前作**:
  - 這是音樂領域唯一的直接證據,顯示原版 NFT 配小 KL 在 v1 上可行:Rubric TTM 在 v1 上 125 次更新、KL 1e-3,三指標同升 [wang2026rubric]。
  - Policy 規模效應 [gao2023scaling];能力與 hacking 的關係及相變 [pan2022effects]。
  - 兩代架構差異 [gong2025acestep; gong2026acestep15]。
- **已知**:沒有 TTM 文獻做同配方的跨骨幹 hacking 比較。
- **新的部分**:同一演算法、RM 與預算下的 v1 對 1.5 比較。可量測的機制候選包括:
  - (a)v1 的 mel-DCAE+聲碼器管線與 1.5 的 48 kHz 波形 VAE,在可表達頻寬上的差異(作者自述 v1 高頻瞬態弱);
  - (b)3.5B 與 2B 的規模差;
  - (c)mT5 與 Qwen3 嵌入;
  - (d)1.5 的訓練史:1.5 論文稱已對 DiT 做內在 RL(DiffusionNFT),但哪些釋出權重包含此步驟,文中不明確,需查證;
  - (e)初始 reward 分布與頻譜分布的差異。
- **風險:中(新穎性)/高(因果性)**。新穎性尚可,但混淆因素無法逐一隔離,只能定位為假說;若只報「1.5 較易崩」而沒有機制量測,貢獻有限。

### D4. 多 RM ensemble 是否抑制 hacking
- **最接近的前作**:
  - WCO/UWO 與「mean 不保守」[coste2024ensembles];
  - 共同錯誤無法靠 ensemble 消除 [eisenstein2024herding];
  - 成員相關性移動過度最佳化點 [moskovitz2023constrained];
  - T2I 中 ensemble 只部分有效 [hong2026understanding];
  - 異質上界誘發 hacking [ba2026pgot];
  - 五個 MOS 預測器聯合最佳化仍無感知改善 [klement2026mosmaxxing]。
- **已知**:ensemble 部分有效;共同偏差會讓 ensemble 失效;min 比 mean 保守。
- **新的部分**:
  - 檢驗 M3、Audiobox CE/PQ 是否**共享同一個低通偏好方向**(劑量反應斜率同號、梯度方向 cosine)。
  - 給出 mean/min 失效的簡單條件並以實測確認。〔推〕若 r_i = g + c + e_i,其中 c 是所有成員共有的偏差分量,則 mean = g + c + ē,且 min ≥ g + c + min_i e_i。兩者都保留 c;min 只壓抑個別誤差 e_i。
- **風險:高(定性結論)/中(音樂域機制)**。「共同偏差使 ensemble 失效」已由 Eisenstein et al. 與語音研究建立;本專案應把重點放在**哪個聲學方向是共同偏差**,而不是重述 ensemble 不夠。

### D5. EMA 與訓練動態
- **最接近的前作**:post-hoc EMA [karras2024edm2];EMA 的隱性正則 [moralesbrotons2024ema];EMA 作為重置或錨點 [noukhovitch2023elastic; rame2024warp];NFT 的 soft update [zheng2025diffusionnft]。
- **已知**:EMA 降噪、有落後,解與最後一步不同。
- **新的部分**:
  - 釐清 RL 微調中 EMA 的三種角色:評估權重、取樣策略、正則錨點。
  - 以 raw 與 EMA 的落後量,解釋「EMA 看起來較保守」是延遲還是真的抑制。
  - 測試 raw–EMA 的 reward 差、頻譜差能否作為預警信號。
- **風險:中**。數學是教科書等級;新意在應用與解讀。必須保留預註冊的 EMA 主結果。

### D6. 自適應參考、梯度平衡、信任域、primal-dual、梯度投影、多目標
- **最接近的前作**:
  - 自適應 KL [ziegler2019finetuning];reward 自適應 KL [zhu2026crd];gated 正則與參考更新 [he2025gardo];
  - 約束對齊 [khalafi2025constrained; moskovitz2023constrained];乘子振盪 [stooke2020pid];
  - PCGrad、CAGrad、GradNorm、MGDA;rewarded soups;
  - 資料正則 [ye2025ddrl; chen2024dlpo; ouyang2022instructgpt];χ² 佔用度量 [laidlaw2025correlated]。
- **已知**:這些方法在 LLM 或影像上都已存在;擴散上的 primal-dual 也已有。
- **新的部分**:
  - 「針對已識別 hacking 通道的約束」:對可解釋的聲學統計量(相對 base 的頻譜重心或高頻能量比)設不等式約束,以 primal-dual 求解。
  - 在**相同漂移預算**下與通用 KL 比較。
  - 同時檢驗 c_ref 的固定值與自適應控制器。
- **風險:中**。方法本身是已知工具的應用;價值取決於「針對性約束在同預算下勝過通用 KL」的實證。
  - Skalse et al. 的結果暗示只堵一個通道可能出現新的 hack(打地鼠)。必須用獨立評估器與人評確認。

### D7. 崩潰預警
- **最接近的前作**:Pan et al.;Karwowski et al.;InfoRM CSI;Coste et al.(方差);GARDO;AdaScope;Moskovitz et al.
- **已知**:RM 不確定性、潛空間離群、proxy 與 gold 發散都可作為信號。
- **新的部分**:
  - 不依賴 RM 的便宜聲學領先指標:頻譜重心斜率、高頻能量比、rolloff,以及 reward 與獨立指標的發散。
  - 預先註冊閾值,以 leave-one-run-out 與跨 seed 驗證提前量;建規則與驗規則使用不同 run。
- **風險:低~中**。監控概念已知,但音訊生成中的聲學預警及其提前量驗證,本次檢索未見前例。

---

## 4. 最可辯護的 3–5 個貢獻(依可量測性排序)

1. **頻譜變暗型 reward hacking 的機制刻畫(D1)**
   - 主張:音樂 RM 對低通與暗化的偏好可離線量測(劑量反應),且其斜率方向與 RL 漂移方向一致。
   - 主要成本在 CPU,搭配既有音檔與 checkpoint。
   - 前作缺口:DRAGON 只報告美學過擬合,未刻畫方向;語音研究不涉音樂與頻譜方向。
2. **多 RM 的共同偏差審計(D4+D1)**
   - 主張:Audiobox CE/PQ 與 M3 是否同向偏好低通,決定 mean/min ensemble 能否抑制此通道。
   - 以劑量反應同號性與 reward 梯度 cosine 量測,並對照既有 P3E arm 的結果。
3. **DiffusionNFT 參考項係數的相變邊界與更新量分解(D2)**
   - 官方預設 c_ref = 1e-4 在 ACE-Step 1.5 上崩潰、≥0.3 穩定(專案事實,待多 seed 確認)。
   - 補上論文沒有的敏感度資訊,並以 AdamW 實際更新量(非梯度)解釋。
   - 同時把 DDPO 的不動歸因到裁切範圍等可檢驗因素。
4. **聲學預警指標及其跨 run 提前量(D7)**
   - 指標可由既有訓練紀錄與音檔重建,不需新 GPU;須嚴格分開建規則與驗證的資料。
5. **(較弱,定位為假說)v1 與 1.5 耐受性差異(D3)**
   - 至少量測初始頻譜、reward 分布與可表達頻寬,並清楚列出無法隔離的混淆因素。

針對性約束(D6)可作為第 6 項候選,但需要 GPU pilot 且新穎性風險中等。建議在 1–4 完成後,依 gate 決定是否投入。

---

## 5. 先行研究已回答、可省略或降級的 GPU 實驗

| 擬議問題 | 已回答的文獻 | 建議 |
|---|---|---|
| min 聚合是否比 mean 保守 | Coste et al.(全文:mean 不保守;WCO/UWO 減少過度最佳化);Eisenstein et al. | 不需新 GPU run。用既有 P3E arm 驗證,把資源放在「共同偏差方向」 |
| NFT 拿掉負分支會不會崩 | DiffusionNFT §4.4:拿掉負損失,reward 幾乎立刻崩潰 | 省略 |
| η(soft update)的速度與穩定取捨 | DiffusionNFT §3.3、§4.4:η=0 快但易崩,η→1 穩但慢 | 省略掃描;直接沿用其排程,或只在 c_ref 研究中固定 |
| FAD 對樣本數、嵌入、參考集敏感 | Gui et al.、KAD、Tailleur et al.、MAD | 不需生成新音檔。CPU 上改算 FAD∞、KAD、MAD,並報告嵌入敏感度 |
| 單一學習型品質指標被最佳化後,held-out 同源指標也上升但人耳無感 | MOSmaxxing、Ochiai et al.、Asonitis et al.、PESQetarian(語音) | 不為證明此一般現象開新訓練;以既有 checkpoint 做人評確認音樂域即可 |
| 固定 KL 係數能否改善 reward 對漂移的前緣 | Gao et al.(LLM:像 early stopping)與 Flow-GRPO(擴散:不等價)結論分歧 | 不需新的大範圍 KL 掃描。用既有 c_ref run 在 CPU 上畫「reward/獨立指標 對 參考 MSE(或 ‖Δθ‖)」曲線,擬合 Gao 的函數形式 |
| DDPO 不加 KL 會不會 hack | DDPO 原論文已報 exploitation;PRDP 與 Flow-GRPO 亦有 | 省略。重點改為 DDPO 為何不動(檢查 clip 設定) |
| 權重插值能否取得取捨前緣 | Rewarded soups;Jena et al.(LoRA scaling 的限制) | 不需訓練。對既有 LoRA 做推論期縮放或插值,只需少量 GPU 推論 |

**附帶可在 CPU 上做、能補強 D1 的分析(建議)**:
- 在 RM 的訓練資料上比較勝出與落敗片段的頻譜重心與頻寬分布,檢驗偏好標註本身是否帶有頻寬或亮度偏好。若 M3 的訓練資料含 MusicPrefs,注意它涵蓋 7 個系統,系統間可能有頻寬差異(未查證),需以系統為分層變數。
- 同一失真施加在真實錄音與生成音檔上,比較 RM 反應,以分離 RM 偏差與生成器分布漂移。

---

## 6. 未驗證的來源(本文不依賴)

| 線索 | 狀態 |
|---|---|
| Altman, *Constrained Markov Decision Processes*(1999,專書) | 未擷取,未引用 |
| Polyak & Juditsky(1992)迭代平均 | 未擷取,未引用 |
| "Strong Reward Only: Pareto-Guided Multi-Reward Optimization"(ICLR 2026 頁面) | 只見搜尋結果,未取得 arXiv 紀錄 |
| "Rubrics as Rewards"(LLM 評分規準 reward) | 未擷取 |
| "Hallucination in Perceptual Metric-Driven Speech Enhancement Networks"(arXiv 2403.11732) | 只見搜尋結果 |
| NISQA / Mittag et al. 的 bias-aware loss | 只見搜尋摘要 |
| HighRateMOS(取樣率嵌入) | 只見搜尋摘要 |
| YingMusic-Singer(多目標 GRPO 歌聲合成) | 只見綜述的搜尋摘要 |
| "RL with Evolving Rubrics as Rewards for Audio Reasoning"(arXiv 2608.02831) | 只見搜尋結果 |
| TailorPO | 只見搜尋摘要 |
| "Do Language Models Need Music Supervision?"(arXiv 2609.23665) | 只見搜尋結果 |

**僅出處未驗證(論文本身已驗證,bib 以 arXiv 標示)**:
- DDPO、Moskovitz et al.、LAION-CLAP、Safe RLHF、InstructGPT、rewarded soups、Skalse et al.、Karwowski et al.、ImageReward、Adjoint Matching、MusicRL、MAD 等的正式會議出處;
- Gui et al. 的 ICASSP 2024(arXiv 只寫「submitted」);
- SMART 的 AIMC 2025。

**刻意未使用的內容**:
- ACE-Step 1.5 Table 1 的 v1 與 1.5 數值(欄位對應不確定);
- DLPO 比較基線的具體清單(只見搜尋摘要)。

---

## 7. 寫作與主張衛生提醒

- 每個主張標明層級:定理(如 Skalse、Karwowski 的形式結果)、文獻實證(多為 LLM 或影像,外推到音樂須說明)、本專案實測、本文推導。
- 「KL 是否等於 early stopping」在文獻中未定論(Gao 對 Flow-GRPO),不要寫成既定事實。
- DiffusionNFT 參考項是官方程式碼的實作細節,不是論文的一部分。引用時要寫成「官方實作 `train.beta`(預設 1e-4)」。
- ACE-Step 1.5 已用 DiffusionNFT 做內在 RL。討論 v1.5 的耐受性前,應先確認所用權重是否包含該 RL 階段。
- 音樂 RM 的偏差證據目前只有 SongEval 曲風捷徑一篇已發表;M3 的低通偏好若成立,是新證據,但需公開評估器作為對照。
