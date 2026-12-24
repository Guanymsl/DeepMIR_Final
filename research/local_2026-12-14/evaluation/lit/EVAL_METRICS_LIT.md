# 文字生成音樂(TTM)標準評估協議:文獻依據

日期 2026-12-14。僅查網頁/arXiv/GitHub,無執行任何模型。逐篇逐指標明細見 `METRIC_COVERAGE_MATRIX.csv`(每列 = 一篇論文 × 一個指標)。

**證據等級標記**:「全文」= 讀到 arXiv HTML/ar5iv(多為工具摘要式讀取,非逐字);「只讀摘要」;「程式碼」= 直接讀 GitHub 原始碼/README;「(記憶,未核對)」= 未查證。凡「未查到」即查不到,不猜。
**閱讀限制**:arXiv PDF 抓取回傳二進位無法解析,故改用 HTML/ar5iv;Rubric 論文與 DRAGON、MR-FlowDPO、Mustango、AudioLDM2 的 HTML 僅讀前 100k 字元。

---

## 1. 論文存在性與版本核對

| 論文 | 連結 | 版本 | 評估章節/表 | 備註 |
|---|---|---|---|---|
| MusicGen (Copet 2023) | https://arxiv.org/abs/2306.05284 | v3 | Sec 3.3, 4.1-4.2, Table 1, App A.2 | 全文 |
| ACE-Step v1 | https://arxiv.org/abs/2506.00045 | v1 (2025-05-28) | Sec 5.1, 5.2.1-5.2.2, Table 1-2, App B | 全文;作者 Gong, Zhao, Wang, Xu, Guo |
| ACE-Step 1.5 | https://arxiv.org/abs/2602.00744 | v3 (2026-02-06; v1 01-31, v2 02-05) | Sec 5.1-5.3, Table 1-2 | 存在,ID 正確;全文 |
| Rubric-Based Optimization for TTM | https://arxiv.org/abs/2610.03589 | v2 (2026-10-05; v1 10-02) | Sec 3.3.1-3.3.2, 4.4-4.5, 5.4, App A.1/A.7 Table 4-5 | 存在,ID 正確;作者 Wang, Yang, Su, Wu, Koh, Smith;HTML 前 100k/163k 字元 |
| MusicRL (Cideron 2024) | https://arxiv.org/abs/2402.04229 | 未核對版本號 | Sec 3.3, 4.1-4.4, 5.2, Table 1 | 全文 |
| Stable Audio Open | https://arxiv.org/abs/2407.14358 | 未核對版本號 | Sec 5.1, Table 1/2/6 | 全文 |
| MusicLM | https://arxiv.org/abs/2301.11325 | v1 (2023-01-26) | Sec 4.3-4.4, 5, Table 1, App A/B | 全文 |
| AudioLDM 2 | https://arxiv.org/abs/2308.05734 | v3 (2024-05-11) | Sec IV-B/C, V-B, Table III | 前 100k 字元 |
| Mustango/MusicBench | https://arxiv.org/abs/2311.08355 | v3 (2024-06-03) | Sec 2.3, 4.4-4.7, Table 2-3 | 前 100k 字元 |
| JEN-1 | https://arxiv.org/abs/2308.04729 | v2 | Sec V-A, Table II | 全文 |
| DRAGON | https://arxiv.org/abs/2504.15217 | v2 (2025-11) | Sec 4.3-4.4, 5.1, 5.6, Table 2 | 前 100k 字元 |
| MR-FlowDPO (Meta) | https://arxiv.org/abs/2512.10264 | v2 | Sec 3.3, 4.1-4.3, 5.2, A.1 | 前 100k 字元 |
| AIME 基準 | https://arxiv.org/abs/2506.19085 | v1 (ICASSP 2025) | Figs 3-5(無編號表) | 全文 |
| MAD / MusicPrefs | https://arxiv.org/abs/2503.16669 | v1 (2025-03-20) | Sec 3, 4, 5; Table 2, 4, 5 | 全文 |
| ICME ATTM Grand Challenge | https://arxiv.org/abs/2605.21538 | v2 (2026-06-23) | Sec V-B..V-F; Table II-III | 全文 |
| Gui 2024 (fadtk) | https://arxiv.org/abs/2311.01616 | v2 (2024-03) | Sec 2 Eq 1, 3.1-3.3, 4.1-4.4, Table 1-2 | 全文;fadtk README 與 model_loader.py 已讀 |
| Kilgour 2019 | https://arxiv.org/abs/1812.08466 | v4 (2019-01-17) | Sec 3.1 Eq 1, 3.2, 4.2, 5.3, App B | ar5iv 全文 |
| Chong & Forsyth 2020 | https://arxiv.org/abs/1911.07023 | v3 (2020-06-15) | 未取得章節/式號 | **只讀摘要** |
| Bińkowski 2018 (KID) | https://arxiv.org/abs/1801.01401 | v5 (2021-01-14) | Sec 4, Eq 1, Fig 1, App D | ar5iv 前 100k 字元 |
| LAION-CLAP | https://arxiv.org/abs/2211.06687 | v4 | Sec 2.1, 3.4, 4.1, Table 1/3/5/6 | 全文 + README |
| MS-CLAP | https://arxiv.org/abs/2206.04769 | v1 | — | **只讀摘要** |
| MuQ / MuQ-MuLan | https://arxiv.org/abs/2501.01108 | v2 | Sec Model Settings, Table 5 | 全文 + README |
| Audiobox Aesthetics | https://arxiv.org/abs/2502.05139 | v1 | Sec 3-4, Table 1, 3-7 | 全文 + README |
| Song Describer Dataset | https://arxiv.org/abs/2311.10057 | 無版本號;Zenodo v1.0.0 | Sec 2, 3, App A, Table 1-5 | 全文 + Zenodo |
| MERT | https://arxiv.org/abs/2306.00107 | v5 | Sec 3.2, 4.1, 4.3 | 全文 |
| PaSST | https://arxiv.org/abs/2110.05069 | v3 | Sec 3.1, 4.1 | 全文 |

---

## 2. 指標逐項

### 2.1 FAD / FD 通式(frame 級,不是 clip 級)

- 定義(Kilgour 2019 Sec 3.1 Eq 1;Gui 2024 Sec 2 Eq 1):對參照集 r 與測試集 t 的嵌入各配一個多變量高斯,FAD = ‖μ_r − μ_t‖² + tr(Σ_r + Σ_t − 2(Σ_r Σ_t)^{1/2})。
- **池化層級**:Gui 論文沒有明說 frame/clip;其樣本數分析以「嵌入框」為單位(Sec 3.3)。fadtk 程式碼 `get_embedding` **不做任何池化**,每個模型都回傳框/視窗級序列(model_loader.py,程式碼)。stable-audio-metrics 的 FD_openl3 同樣「無 clip 級池化,所有 hop 框嵌入合併後取 mean/cov」(openl3_fd.py,程式碼)。→ 結論:**標準 FAD 是 frame 級統計**。audiocraft 的 VGGish FAD 呼叫 Google 的 `create_embeddings_main`,池化細節在該外部程式內,本次未讀(未查到)。
- 「有效樣本」陷阱(我的推論,非論文主張):統計在框上,但框來自少數 clip,框之間強相關,所以 n_clip 小時協方差估計仍不穩。
- **FAD∞**(Gui Sec 3.3):對框做放回重抽樣,在多個樣本數算 FAD,線性外推到 N=∞(Fig 1)。原理來自 Chong & Forsyth 2020 的 FID∞(只讀摘要:對有限樣本分數外推到無限樣本)。fadtk 以 `--inf` 啟用;`--indiv` 為 per-song FAD(單曲對參照分佈)。
- **KID**(Bińkowski 2018 Sec 4, Eq 1):多項式核 k(x,y)=(xᵀy/d+1)³,不偏 MMD²_u,不假設高斯;FID 的偏差在 n=10,000 仍約 8.1(CIFAR-10 train vs test, Fig 1),作者說 FID 只在相同 n 下可比。KID 用於音訊的標準實作:**未查到**。

### 2.2 FAD-VGGish / FD-VGG

- 嵌入:VGGish,128 維,16 kHz mono;VGGish 原 README 為「非重疊 0.96 s」64 mel 框,訓練於 YouTube-8M 的早期版本(tensorflow/models README)。Kilgour 論文 Sec 3.2/App A 經 ar5iv 讀到為「1 s 窗、每 0.5 s 一個、重疊 50%」,兩者不一致,**未核對何者對應官方 FAD 程式的實際預設**。
- 官方程式:google-research/frechet_audio_distance(TF);需自行下載 `vggish_model.ckpt`。audiocraft 的 fad.py 以 16 kHz mono 包裝它;MusicGen、MusicLM(Table 1)、AudioLDM 2 沿用 VGGish FAD。fadtk 的 `vggish` 後端為 `harritaylor/torchvggish`(torch.hub),**與 TF 官方版是否數值一致:未查到**。
- Kilgour 實驗:5 s clips,540 h 背景集 / 60 h 評估(Sec 4.2);與人類相關 0.52 vs SDR 0.39(Sec 5.3)。
- Gui Sec 4.2/4.4:VGGish 對音樂品質(MQ)只略優於隨機,與 AQ/MQ MOS 相關差。MAD 論文 Table 2:FAD-VGGish 對 MusicPrefs Kendall τ=0.14(p=0.77)。

### 2.3 FD-OpenL3(Stable Audio 路線)

- 程式 `stable-audio-metrics/src/openl3_fd.py`:`openl3 load_audio_embedding_model(input_repr="mel256", content_type=music|env, embedding_size=512)`,立體聲 L/R 各嵌入後串接為 1024 維;peak 正規化後 soxr 重採樣(主程式 model_sr=44100,註解 up to 48 kHz);openl3 視窗 1 s、hop 0.5 s;所有框併集取 mean/cov。無最小樣本數檢查。
- 參照:Song Describer(instrumental 586 captions / 全部 1106),AudioCaps test(4875)(Stable Audio Open Sec 5.1, Table 1/2/6)。論文只報單一數值,無 CI。

### 2.4 FD-MERT(標明層數)

- 嵌入:fadtk `MERT-v1-95M-{layer}`,24 kHz,預設 **layer 12**,預設 `limit_minutes=6`,輸出 `[timeframes, 768]` 且不池化(model_loader.py)。
- 層數證據:Gui Sec 4.2/4.4(經摘要):MERT layer 4 是測試中最好的 MERT 層,對 AQ 弱、對 MQ 與 CLAP 相當。MAD(Mauve,非 FD)用 MERT-v1-330M,最佳合成設定 layer 24 + max-pool,平均 τ=0.84(App B Table 5);Table 2 實際用的層**未明說**。
- 因此「FD-MERT」沒有單一標準層;若採用必須同時報 size 與 layer。MERT 論文本身未說明層與 FD 的關係(只做 probing, Sec 4.1)。

### 2.5 FD-CLAP / FAD-CLAP

- fadtk 兩種:`clap-laion-{audio,music}` = LAION-CLAP,**audio = 630k-audioset-best.pt (HTSAT-tiny);music = music_audioset_epoch_15_esc_90.14.pt (HTSAT-base)**,48 kHz,**10 s 窗、hop 1 s**,每窗一個 512 維嵌入;`clap-2023` = MS-CLAP `CLAP_weights_2023.pth`,44.1 kHz,**7 s 窗、hop 1 s**,1024 維(model_loader.py,程式碼)。
- Gui Sec 4.2/4.4:CLAP 與 L-CLAP 整體優於其他嵌入;AIME(Fig 3-5):FAD-CLAP-MA 對音樂品質人類偏好相關最高(無數值);ATTM 挑戰 Sec V-B1 亦採 music_audioset checkpoint 作 FAD 特徵。MAD 論文 Table 2 的 FAD-CLAP τ 也僅 0.14,所以「最佳」是相對的,且 AIME 與 MAD 結論不完全一致(MAD 用 MusicPrefs,AIME 用自家 Prolific 資料)。

### 2.6 KL-PaSST(方向、softmax/sigmoid、配對——兩套實作**不同**)

| 項目 | stable-audio-metrics `passt_kld.py` | audiocraft `kld.py` |
|---|---|---|
| 配對 | 以 MusicCaps `ytid` 檔名對齊逐 prompt 的真實音訊 | 以 batch index 逐位對應(shape 須相同) |
| 機率 | **softmax**(註解說 AudioSet 通常 sigmoid,依 MusicGen 改 softmax) | **softmax**,從不用 sigmoid |
| 方向 | `F.kl_div((ref_p+1e-6).log(), gen_p, reduction='sum')` = KL(gen‖ref) | `kl_divergence(pred,target)` 為 `kld_pq`,`kld` = `kld_pq`;另輸出 `kld_qp`、`kld_both`;方向細節未逐行核對 |
| 取樣率/視窗 | 32 kHz mono;peak −1 dB;10 s 窗、重疊 5 s;短於 15% 視窗丟棄 | 32 kHz mono;不重疊 10 s 切段;<0.15 s 丟棄 |
| 池化 | **clip 級**:跨窗平均 logits 後再 softmax | **segment 級**:各段機率平均,最後以 segment 數加權(長 clip 權重較大) |
| 平均 | 逐檔 KL 求和 / 成功檔數 | 總和 / segment 數 |
| 權重 | `hear21passt get_basic_model(mode="logits")`,預設 checkpoint 未寫明 | hear21passt 0.0.19(docs) |

- 論文端:MusicGen Sec 3.3 只說「AudioSet 分類器 (Koutini 2021)」,**未說方向、softmax/sigmoid**;AudioLDM 2 Sec IV-B 說 Patchout transformer(依 AudioGen);Song Describer 論文與 JEN-1 未命名。→ **同為 "KL" 的數字不可直接互比**,必須聲明實作。
- 關鍵限制:KL-PaSST 需要「與每個 prompt 配對的真實音訊」。

### 2.7 CLAP score

- 定義:音訊嵌入與文字嵌入的 cosine,逐對平均(audiocraft `clap_consistency.py`;AudioLDM 2 Eq 9)。
- audiocraft:HTSAT-tiny、roberta-base 分詞、48 kHz mono、**無分窗**、文字截至 77 token,checkpoint 由使用者提供;MusicGen 附錄 A.2 fn10 提 `music_audioset_epoch_15_esc_90.14.pt`,但脈絡是文字編碼器消融,**不能確認就是 CLAP score 所用**。
- stable-audio-metrics:預設 `630k-audioset-fusion-best.pt`(HTSAT-tiny、fusion),48 kHz mono,peak −1 dB + int16 量化,整段交給 laion_clap(fusion 內部處理長音訊;論文 Sec 3.4:長音訊=全域降採樣+隨機 3 段 10 s)。
- 因此 **MusicGen 路線、Stable Audio 路線、ATTM/MR-FlowDPO 路線(music_audioset)用的 checkpoint 不同,數值尺度不同**(Stable Audio Open 的 0.29-0.43 與 MusicGen 表值不可比)。
- 與人類的一致性:MAD Table 2 CLAP score τ=0.10(MusicPrefs);AIME:音樂訓練的 CLAP 與文字對齊人評相關最高。Rubric 論文只說「music-trained contrastive model」,**未命名**。

### 2.8 MuQ-MuLan 相似度

- 模型:`OpenMuQ/MuQ-MuLan-large`(HF);MuQ 音訊塔 + xlm-roberta-base + 8 層 Transformer,512 維(論文 630M,model card ~700M);**嚴格要求 24 kHz**;訓練輸入 10 s,README 範例直接整檔輸入,**未規定長度/分窗**;README 註解為 dot-product `calc_similarity`(是否已 L2 正規化:未查到)。程式 MIT;**權重 CC-BY-NC 4.0**。訓練資料:~130K h 內部音樂-文字對(論文),**公開性與重疊未查到**。
- 評估:zero-shot MagnaTagATune ROC-AUC 79.3 / PR-AUC 29.3(Table 5)。與人類偏好的一致性分析:**未查到**。
- 注意:ACE-Step v1 Fig 3a 稱 "Mulan",其引用 [60] 實為 MuQ,論文內部不一致(工具摘要)。MusicLM 的 MCC 用 Google 未公開的 MuLan,**≠ MuQ-MuLan**。

### 2.9 Audiobox Aesthetics(PQ / CE / CU / PC)

- 定義(Tjandra 2025):四軸 1-10 分,PQ 技術品質、PC 成分複雜度、CE 享受度、CU 可用性;12 層 768 維 WavLM 式 Transformer(層加權和)+ 各軸預測頭;輸入 16 kHz mono;訓練隨機 10 s;**推論為 10 s 滑窗、依長度加權平均**。訓練 ~97k 樣本 ~500 h(三領域各 1/3),AES-Natural 2,950 筆(1k 音樂)。
- 與人類相關:AES-Natural(Table 5-7)軸對軸 PCC 高,例如音樂 PC 0.905;公開音樂集比 PAM 略弱(Table 3-4)。
- 權重 `facebook/audiobox-aesthetics`;授權「大部分 CC-BY 4.0」(README),權重授權未單獨說明。
- 無需參照集;但 Rubric、ACE-Step 1.5 都報「四軸平均」或四軸;MR-FlowDPO 報 PQ(Aes)與 CE。**必須逐軸報,平均會混淆**(我的建議)。

### 2.10 SongEval、MAD

- SongEval(ASLP-lab):Rubric 報五維平均(Coh/Mus/Mem/Cla/Nat);ACE-Step v1/1.5 引用。僅讀二手描述,**checkpoint 版本未查到**。
- MAD(Mauve on MERT-v1-330M):MusicPrefs 上 τ=0.62(p=0.07);Table 2 數字全表只含 7 個系統配對,p 值大,**統計力有限**。

### 2.11 Diversity 指標

- 本次**未查到**有標準化且被多篇採用的音樂 diversity 指標。MAD 論文把 MusicCaps 用於「diversity 的 meta-evaluation」(Sec 3 摘要);DRAGON 把 Vendi diversity 當 reward(僅搜尋摘要,未核對全文)。MusicGen/MusicLM/Stable Audio Open/ACE-Step/Rubric 均未報 diversity。若要報,建議自定義(例:同 prompt 多 seed 的嵌入間平均距離),但**這是建議,非文獻標準**。

### 2.12 Human preference 協定

| 研究 | 協定 | 規模 | 統計 |
|---|---|---|---|
| MusicGen Sec 3.3/4.1 | MTurk,OVL/REL 1-100,CrowdMOS 篩選,−14 dB LUFS | 40 樣本,每樣本 ≥5 rater | mean + CI95 (Table 1) |
| AudioLDM 2 Sec IV-C | MTurk,5 點 Likert | 每 clip ≥10 raters | 平均 |
| MusicLM Sec 5 | 成對,5 點 Likert,忽略音質 | 1,200 ratings | 勝場計數,無 CI |
| MusicRL Sec 4.3/5.2 | 成對,三 raters,1-5 分三面向 | 303 評分/比較,101 內部 prompt | Wilcoxon signed-rank;無 CI |
| Rubric Sec 4.5/5.4 | 40 MusicCaps caption(排除人聲),30 s,同 seed,可選「無偏好」 | 7 聽者,52 判斷,36/52=69% | 95% bootstrap CI 48-89%;sign test p=0.008 |
| MR-FlowDPO Sec 4.3/5.2/A.1 | 5 位專業標註者,100 triplets,共識過濾 | 100 | 淨勝率,item-level bootstrap 1000 次,95% CI |
| DRAGON Sec 5.6 | 5 s 片段,−23 LUFS | 21 raters × 40 prompts | win rate ~60-61%(文內數字不一致) |
| ACE-Step v1/1.5 | A/B 盲測 + Likert/Bradley-Terry | v1: 32 人;v1.5: 人數未述 | 無 CI |
| MusicPrefs (MAD Sec 4) | MTurk 成對,fidelity 與 musicality 分開 | 2,520 對(21 系統對 × 120) | Kendall τ |
| AIME (Sec 4) | Prolific,>2,500 人,~15,600 成對 | 6,000 clips(12 模型×500) | Elo / Bradley-Terry |

自動指標與人類一致性證據:Kilgour 0.52;MAD Table 2(FAD 0.14,CLAP score 0.10,MAD 0.62);AIME(FAD-CLAP-MA 最佳);Gui Fig 5(CLAP/L-CLAP 最佳,VGGish 差)。**注意**:Gui Fig 5 caption 寫 "lower PCC is better",與目標矛盾,論文內未解(工具摘要)。

---

## 3. Reference 資料集稽核

| 資料集 | 授權 | 取得 / 大小 | 能否配對 MusicCaps caption | 污染風險 |
|---|---|---|---|---|
| **MusicCaps** | 標註 CC-BY-SA 4.0(HF 資料卡);**音訊無授權資訊,不含音訊** | HF/Kaggle 為 CSV(ytid, start_s, end_s, caption, aspect_list, is_balanced_subset, is_audioset_eval),5,521 列(2,858 AudioSet eval + 2,663 train);需用 yt-dlp+ffmpeg 自 YouTube 切 10 s | 本身即 caption 來源,是唯一可逐 prompt 配對者 | **本身來自 AudioSet**(見下) |
| **Song Describer** | caption CC BY-SA 4.0;音訊逐檔 CC(audio_licenses.txt) | Zenodo 10072001 v1.0.0,audio.zip 3.3 GB;1,106 captions/706 錄音(validated 746/547);最長 2 min,95% 為 2 min;320 kbps 44.1 kHz MP3 | **否**:有自己的 caption,不是 MusicCaps caption;可「逐 SDD caption」配對,Stable Audio Open 即如此 | 音源是 MTG-Jamendo 測試 split-0(Sec 2);同時用 MTG-Jamendo 作參照會重疊 |
| **MusicBench** | 論文未述授權(Sec 7 稱 MusicCaps 片段為 YouTube CC) | 由 MusicCaps 擴增 52,768 樣本,10 s(用到 5,479 可用 clip) | 是 MusicCaps 衍生(含擴增/重寫 caption) | 同 MusicCaps;且含人造增強 |
| **FMA** | 程式 MIT;metadata CC BY 4.0;音訊依藝術家所選授權(未逐曲查) | fma_small 7.2 GiB/8k;medium 22 GiB/25k;large 93 GiB/106,574 (30 s);full 879 GiB | 否(無 caption) | fadtk 建議 FMA-Pop:README `fma_pop_tracks.csv` 含 4,839 個 ID,Gui 論文寫 4,230 首,**兩者數量不一致,未查到原因** |
| **MTG-Jamendo** | 音訊 CC 逐曲(audio_licenses.txt);metadata CC BY-NC-SA 4.0;非商業研究 | raw_30s 55,701 曲,320 kbps MP3 約 508 GB(低品質 156 GB) | 否 | ATTM 挑戰用其隱藏器樂 1000 曲當 FAD 參照 |

**MusicCaps 下架比例**:**未查到現況數字**。僅有間接證據:MusicBench 在 2023 年可用 5,479/5,521 clip(約 0.8% 缺失,Sec 2.3);Rubric 與 stable-audio-metrics 都以 5,521 檔為基準(後者要求 5,521 檔 MusicCaps)。**必須自己重抓並回報實際成功筆數**(今天的數字很可能高於 0.8%,但無資料,屬推測)。

**污染/重疊矩陣**

| 評估模型 | 訓練資料 | 與 MusicCaps 的關係 |
|---|---|---|
| PaSST (KL) | AudioSet(1,893,693 訓練 segments, 527 類;Sec 4.1) | **MusicCaps 的 2,663 筆來自 AudioSet 訓練 split**,直接落在 PaSST 訓練資料內;2,858 eval 筆不在。這是 KL-PaSST 在 MusicCaps 上的最大污染來源(**推論:依兩事實拼接,論文未直接檢驗**) |
| VGGish (FAD) | YouTube-8M 早期版本(tensorflow README) | YouTube 影片重疊程度:未查到 |
| LAION-CLAP | LAION-Audio-630K(633,526 對,4,325 h;**不含 AudioSet**,Table 5);但 `*audioset*` checkpoint 另加 AudioSet,`music_audioset` 另含音樂資料(README 未列名) | music_audioset 與 630k-audioset 皆含 AudioSet → 與 MusicCaps 的 AudioSet 來源有潛在重疊;所用「音樂資料」名稱:未查到 |
| MS-CLAP 2023 | 2022 版 128k 對(abstract);2023 權重訓練資料:未查到 | 未查到 |
| MERT | ~160K h 網路挖掘(330M);95M 用 1K h;public 版 Music4All 910 h | 論文**未討論**與 MusicCaps/AudioSet 重疊 |
| MuQ-MuLan | ~130K h 內部音樂-文字對 | **未查到** |
| Audiobox Aesthetics | ~97k 人標樣本,~500 h,音樂約 1/3 | 來源未查到;不需要參照集 |
| 以 MusicCaps 為評估基準的生成模型 | MusicGen 等:授權音樂;ACE-Step 等 | MusicCaps 的評估音訊不應用於訓練 reference-based 指標 |

另:Gui Sec 3.1/Table 2 指出 MusicCaps 有大量低品質音訊,FAD 以它為參照時與人類 MQ 相關差;MusCC(289 首錄音室品質)改善 MQ 預測,尤其 CLAP/L-CLAP(Sec 4.4)。MAD 論文同樣不把 MusicCaps 當參照(只用於 prompt)。

---

## 4. 建議協議

### 4.1 最小標準設定(跨研究可比)

1. **文字提示/配對來源**:MusicCaps 官方 `is_balanced_subset`(1,000 筆)或 Rubric 的 553 test captions(5,521 = 4,416/552/553,Sec 3.3.1)。若須與 Rubric 比,用其 553。
2. **FAD(參照為高品質音樂,非 MusicCaps)**:fadtk,`clap-laion-music`(music_audioset_epoch_15_esc_90.14,48 kHz,10 s 窗 hop 1 s)+ `--inf` 報 FAD∞;參照集 FMA-Pop(fadtk 推薦;4,230 或 4,839 首,須記錄採用的清單)。另報 `vggish` FAD 與 `MERT-v1-95M-{layer}`(層數明列)作為與舊文獻對照。
3. **FD-OpenL3 / KL-PaSST / CLAP score(Stable Audio 路線)**:stable-audio-metrics 原樣使用(48 kHz / 32 kHz / 48 kHz;CLAP 為 630k-audioset-fusion-best.pt),並**同時**報 MusicGen 路線(audiocraft)以對照歷史數字,但註明 CLAP checkpoint 與 KL 平均方式不同。
4. **KL-PaSST 參照**:須逐 prompt 的真實音訊。只有 MusicCaps 能與 MusicCaps caption 配對;其 AudioSet 訓練 split 的 2,663 筆與 PaSST 重疊,建議**只用 `is_audioset_eval=True` 的 2,858 筆**(推論,非文獻做法)並報告實際可下載筆數。
5. **MuQ-MuLan**:24 kHz,整段 vs 10 s 分窗需明文宣告(README 未規定);權重為 CC-BY-NC。
6. **Audiobox**:原 repo,逐軸 PQ/PC/CE/CU,不要只報均值。
7. **人評**:成對偏好 + 「無偏好」,≥5 位獨立聽者/比較,同 seed,盲測、隨機順序、響度正規化(−14 到 −23 LUFS),報 bootstrap CI 與 sign/Wilcoxon;避免只用 Rubric 那種 7 人 52 判斷。
8. **取樣長度**:10 s(MusicCaps 原長);另可加 30 s。

### 4.2 n ≤ 300 哪些不可靠

- FAD/FD(框級高斯):Kilgour App B:100 clips 不穩、~300 可用但較不穩、~5,000 理想;Gui:有限樣本偏差 → 必須 FAD∞;MAD 樣本效率分析 625-5,000(App B)。**n≤300 的 FAD、FD-openl3、FD-MERT、FD-CLAP 皆不可靠**(協方差維度 512-1024 vs 框數;推論),需 FAD∞ 並且只在相同 n 比較;可考慮 KID(無偏)但音訊用法未查到。
- KL-PaSST、CLAP score、MuQ-MuLan、Audiobox:為逐樣本平均,可用 bootstrap CI,n≈300-553 通常可估平均差,但 **CI 才是依據**(多數論文不報)。
- 各論文實際樣本:MusicGen ~5.5K(客觀)/40(人評);MusicLM 1,200 ratings;Stable Audio Open 586-4,875;Rubric 553×2 clips/條件(無 CI),人評 40;MR-FlowDPO ~5.5K / 100;DRAGON 2,185 prompts,dataset FAD 用 40 例子集 ×1,000 抽樣;ATTM 100 prompts;ACE-Step v1/1.5 約 20 prompts 的非公開集;MAD 合成評測 5,000 clips×11;AIME 6,000 clips。

### 4.3 與 Rubric-Based TTM 或 ACE-Step 數字比較必須對齊

- **Rubric**(Sec 3.3, A.7 Table 4):553 test captions;每 caption 2 clips(訓練/基底同 seed);MusicGen-small 8 s、ACE-Step 30 s;報「每 caption 先平均 → 減基底 → 再平均」的 delta;DiffusionNFT 取 update 125;CLAP checkpoint **未命名**(需向作者/程式碼確認);Audiobox 四軸平均、SongEval 五維平均。Rubric **不報 FAD/KL**,因此無法與其比 FAD/KL。取樣率未述。
- **ACE-Step v1**(Sec 5.2):20 個自建中英 prompt;FAD 僅用於 20 首真實歌曲的重建;CLAP 用 stable-audio-metrics;無 CI。**ACE-Step 1.5**:Gemini 3 Pro 生成的自建 prompt 集,規模未述,Audiobox 四軸+SongEval,無 CI/seed。兩者的 prompt 集非 MusicCaps,**絕對值不可跨研究直接比**,只能比「同一 prompt 集、同一模型 checkpoint 下的相對差」(推論)。
- 其餘對齊清單:是否含人聲、clip 長度與裁切、取樣率與重採樣方式、peak/LUFS 正規化、seed 數、CFG/scheduler、checkpoint 步數。

## 5. 風險與未解

1. MusicCaps 現況可下載率未知。
2. KL-PaSST 的 hear21passt 預設 checkpoint 名稱與 audiocraft KL 方向細節未讀到。
3. FAD-VGGish 窗長(1 s/hop 0.5 s vs 0.96 s 非重疊)與 TF/torchvggish 一致性未核對。
4. Rubric CLAP checkpoint、取樣率、seed 數未查到。
5. FMA-Pop 4,230 vs 4,839 不一致。
6. 多數論文不報自動指標 CI;AIME、MAD、Gui 結論彼此未完全一致。
7. JEN-1 僅證實 MusicCaps 未平衡集 + 非命名嵌入。
