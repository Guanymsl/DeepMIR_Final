# 論文方法對照:preference learning 與優化

整理日期:2026-11-28。
來源:六篇論文,即組員整理的清單加上投影片 Related Work。

DRAGON、MR-FlowDPO、Rubric-Based 三篇由子代理讀 arXiv HTML 逐節抽取。
標 [摘要] 的數字來自附錄的模型摘要,沒讀到原文,引用前要回原文核對。

## 結論

1. 六篇裡沒有一篇是「用 pairwise 人類偏好(如 MusicPrefs)訓練 reward model」。
   - 唯一用人類標註訓 reward model 的是 DRAGON 的 aesthetics model。
   - 但它用的是絕對分數(1–5)做回歸,不是 pairwise 比較。
2. 有三篇是推論時引導,不訓練模型:DITTO、Reward-Guided Iterative Refinement、LiDAR(Lookahead)。
3. 做微調的三篇都沒有用 DDPO:
   - DRAGON 用 Diffusion-KTO/DPO。
   - MR-FlowDPO 用 flow-matching DPO。
   - Rubric-Based 用 flow-matching DPO 和 DiffusionNFT。

## DRAGON

Bai et al., TMLR 2025, arXiv 2504.15217v2。

### Reward model(§4.1、App. B.1–B.2)

- 資料集 DMA:
  - 800 prompts、1,676 首、2,301 個評分、63 位評分者。
  - 評分是絕對分數,1–5 分,沒有 pairwise 標註。
- 架構:
  - 預訓練的 CLAP audio encoder 加上 kernel regression head。
  - 只吃音訊,不吃文字。
- 論文沒寫的項目:encoder 是否凍結、kernel 種類與頻寬、loss、optimizer、learning rate。
- 輸入處理(setting 4b):
  - 每首取 8 個 chunk,再加 1 個降採樣的全曲 chunk,共 9 個 embedding。
  - 每 10 s chunk 做 peak normalize,縮到 [−0.5, 0.5]。
  - 訓練時每首用 4 個 embedding。
  - label 用全體的 mean/std 正規化。
  - 先對各 chunk 打分再取平均(rate-then-average)。
- 結果(85/15 切分):val PLCC 0.576,per-prompt SRCC 0.484。
- 資料與權重是否公開:論文未說明。

### 優化(§3、§5、App. A、App. E)

- 取樣方式:
  - 每一步 on-policy 生成兩批:同一個 prompt,不同 seed。
  - 逐對比 reward 決定正負樣本。
  - 分佈型 reward 改用 Algorithm 1 的貪婪交換。
- Loss:Diffusion-KTO(eq. 8)。
  - A_θ = ||x0 − f_ref(x_t,t)||² − ||x0 − f_θ(x_t,t)||²
  - 這是 x0 預測的形式,用在 flow matching 要先換成 velocity 形式。
- 參考模型與 β:
  - β(t) = 5000。
  - ref model 凍結不更新。
  - 沒有額外的 KL 項。
  - demonstration 有 90% 來自 f_θ、10% 來自 f_ref。
- 訓練設定:
  - Adam,固定 LR 3e-6,grad clip 45。
  - 每步 80 個 demonstration,即 40 prompts × 2。
  - condition dropout 10%。
  - 取樣用 40 步 DPM sampler 加 CFG++。
- 規模:訓練 3–5 天,4–8 張 A100。
- 全量微調還是 LoRA:未寫。
- Base model:Presto latent diffusion,32 s、mono、44.1 kHz。

### 評估

- 2,185 個 prompt。
- 人評:21 人 × 20 對,5 s 片段,響度統一到 −23 LUFS。
- win rate 為 60.24% 和 60.95%。

## MR-FlowDPO

ICASSP 2026,arXiv 2512.10264v2。

- Reward:
  - CLAP 文字對齊:laion_clap `music_audioset_epoch_15_esc_90.14.pt`。
  - Audiobox Aesthetics:製作品質。
  - HuBERT:語意一致性。
- 沒有用人類偏好訓 reward model。
- 配對方式(Alg. 1,MRSD):
  - 20K prompts × 16 samples。
  - 主軸差距要大於 95 百分位,其他軸差距要大於中位數,才保留。
  - 每個主軸 30K 對,共 90K 對。
- Loss(Eq. 2):
  - flow-matching DPO,以 vector-field 誤差 ||u_t(z_t;θ) − v_t||² 取代 noise 誤差。
  - β = 2000,t ~ U(0,1),ref model 凍結。
- 訓練設定:
  - AdamW,(0.9, 0.999),eps 1e-8,weight decay 1e-2。
  - peak LR 1e-6,前 1K 步線性 warmup,之後線性衰減。
  - batch 32,10 epochs。
- 全量微調還是 LoRA:未寫。
- App. B.5:用 32K 人類標註對和 32K MRSD 對訓練,結果相近。
- 程式碼:https://github.com/lonzi/mrflow_dpo/

## Rubric-Based Optimization

arXiv 2610.03589v2。

- Base model:ACE-Step v1 3.5B(不是 1.5),權重凍結,只訓 LoRA。
- Reward:
  - 用現成的 audio-LLM 依 7 維 rubric 打 0–10 分,再加權合成。
  - 評分模型:Music Flamingo、Qwen2-Audio、Qwen3-Omni。
  - 沒有用人類偏好訓 reward model。
- 優化方式 (a):離線 flow-matching DPO。
  - 每個 prompt 生成 6 個候選,前 2 名配後 2 名。
  - β = 500 [摘要],LoRA r16 [摘要]。
- 優化方式 (b):線上 DiffusionNFT。
  - G = 4 [摘要],KL 係數 1e-3,LR 3e-4。
  - LoRA r32、α64 [摘要]。
- Prompts:
  - MusicCaps 5,521 條,切成 4,416 / 552 / 553。
  - 片段長 30 s [摘要]。
- 評估:
  - 自動指標:CLAP、SongEval、Audiobox-Aesthetics。
  - 人評:40 個 captions、7 人、52 次判斷,69% 偏好訓練後模型 [摘要]。

## 推論時方法(不訓練)

- DITTO(ICML 2024):
  - 對初始 noise latent 做梯度最佳化,可用任何可微 loss。
  - 速度慢,論文表格為 82.192 對 1.456。
- Reward-Guided Iterative Refinement(Uehara et al., ICML 2025):反覆「加噪 → reward 引導去噪」。
- LiDAR / Lookahead Sample Reward Guidance(ICML 2026):
  - 用少步 lookahead 樣本的 reward 做閉式引導。
  - 不需要反向傳播穿過網路。

## 清單外、但直接相關

- TuneJury(arXiv 2606.17006):用 pairwise 人類偏好訓的 reward model。
  - 訓練資料:MusicPrefs、Music Arena、AIME、SongEval。
  - 特徵:凍結的 CLAP-Music 加 MERT。
  - Head:MLP 2048→1024→512→256→128→1,接 BatchNorm、ReLU、Dropout 0.5。
  - Loss:RankNet;tie 視為 0.5。
  - 論文報告 held-out 準確率 70.9%。
- Improving TTM with Human Preference Rewards(arXiv 2606.21670)把 TuneJury 當成 post-training 的 reward。

## RM v3:照 DRAGON aesthetics model 實作

程式在 rm/dragon_features.py、rm/extract_dragon.py、rm/train_rm_dragon.py。

### 論文有寫、照做的

- Encoder(§5.1):
  - 論文原文是 "music-specializing LAION-CLAP checkpoint"。
  - 我們用 HF 上的 `laion/larger_clap_music`(safetensors),凍結不訓練。
  - 論文沒寫用哪個 checkpoint 檔;laion_clap 的 .pt 是 pickle,不能用。
- Chunk 長度:10 s、48 kHz。
- Peak normalization(setting 4b):每個 10 s chunk 縮到 [−0.5, 0.5]。
- 訓練時每首用 4 個 embedding,均勻分佈、彼此部分重疊(setting 2、4)。
- 推論用 8+1 個 embedding(App. C.2):
  - 8 個均勻分佈、部分重疊的 chunk。
  - 加 1 個降採樣 chunk:把整首壓縮成 10 s。
- 打分方式:對每個 chunk 打分後取平均(rate-then-average)。
- 只用音訊,不用文字。
- Label 用全體的 mean/std 標準化。

### 論文沒寫、我們自己補的

- 「Kernel regression」我們實作成 kernel ridge regression,每個訓練 chunk embedding 都當一個 anchor。
  - 依據是 App. B.2 setting 6 的說法:訓練 embedding 變多會讓 "the kernel matrix in the prediction head" 變大。
- Kernel 用 RBF,bandwidth 取 median heuristic 乘以 {0.5, 1, 2, 4}。
- λ 用 grid search。
- 超參數都在依 prompt 切出的 validation 上選。

### MusicPrefs 逼我們改的

MusicPrefs 只有 pairwise 標註,沒有 1–5 的絕對分數,所以跑兩個版本:

- `krr`(最接近論文):
  - 每個 clip 的「分數」= 它在那一對裡的勝負:贏 +1、輸 −1、平手 0。
  - 標準化後做 closed-form KRR。
- `bt`:
  - kernel 模型不變,改用 Bradley-Terry pairwise loss,加上 RKHS penalty。

MusicPrefs 的 clip 長 5–30 s,DRAGON 是 32 s:

- 10 s 以下的 clip 只有 1 個 chunk,13 個 embedding 全部相同。

### 驗收方式

和前面的 CLAP、Audiobox 版本用同一道關卡:

- prompt 分組的 5 fold、3 個 seed,fold 切法完全相同。
- 指標是 rm+sys − system_bt,必須大於 0。

## 對照我們的管線

| 我們的步驟 | 論文依據 | 目前做法 | 差異 |
|---|---|---|---|
| RM 訓練(MusicPrefs pairwise) | 清單內無直接依據;最接近 DRAGON aesthetics model;清單外有 TuneJury | BT loss,凍結 encoder 加 MLP。CLAP 版不可用;Audiobox 版 0.71 | DRAGON 是絕對分數回歸、kernel head、9 個 chunk。MusicPrefs 沒有絕對分數,loss 只能改成 pairwise |
| 優化 | DRAGON 的 KTO;MR-FlowDPO 的 FM-DPO;Rubric 的 DPO 與 NFT | 隊上定 DDPO | 六篇都沒有用 DDPO |
| 評估 | MR-FlowDPO 和 Rubric 都用 Audiobox Aesthetics 當評估指標 | — | 如果 RM 用 Audiobox 特徵,Audiobox 指標就不能當獨立評估 |
