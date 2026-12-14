# EVALUATION_PROTOCOL(共用評估協議 v1,2026-12-14)

**用途。** Claude 與 Codex 共用同一套定義。本機與叢集都用同一份程式 `eval_std/`(路徑一律以 `EVAL_*` 環境變數覆寫),標準 reference 類指標則用 fadtk / stable-audio-metrics 原樣執行。

**文獻依據。**
- `lit/EVAL_METRICS_LIT.md`:逐指標的定義、官方程式、權重、取樣率與視窗,附章節號。
- `lit/METRIC_COVERAGE_MATRIX.csv`:48 列「論文 × 指標」。

**不改標準指標的定義。** 統計修正版(FD∞、KID、shrinkage)一律與標準版並列報告。

## 1. 範圍與資料隔離

- **Prompt。** 只用 development 集(候選 prompt 清單的前 300 個)。第 301–600 個是凍結的確認集,任何程式都不得讀取。
- **方法臂。**
  - A0 Base;A1 DDPO;A2 Temporal DDPO;A3 DiffusionNFT;A6 Temporal DiffusionNFT;A6_perm(時間排列對照)。
  - 固定 λ = 0.25;λ 退火;B1;之後的 Robust Normalization 與新方法。
- **里程碑。** 訓練樣本數 640 / 1280 / 2560;每個里程碑都要有 ≥ 3 個訓練 seed。
- **音訊規格。**
  - 48 kHz 雙聲道、30 秒、16-bit WAV。
  - 不做響度正規化;LUFS 另行報告。
  - 生成 seed 用 `seed_for("formal_holdout", seed, example_id)`,與既有 test 評估相同。
- **Manifest 欄位**(`eval_std/build_manifest.py`):`uid, set, budget, arm, training_seed, example_id, generation_seed, transform, caption, path`。
  - `uid = sha1(path|transform)[:16]`;快取依 uid 存放。

## 2. 指標分層

### Tier S:標準、需要 reference、可與文獻比較(本機 BLOCKED,見 `EVALUATION_BLOCKERS.md`)

| 指標 | 實作與權重 | 取樣率 / 視窗 | 池化 | Reference |
|---|---|---|---|---|
| FAD-CLAP-music(主指標) | fadtk 1.1.0 `clap-laion-music`:`music_audioset_epoch_15_esc_90.14.pt`(取自 HF `lukewys/laion_clap`,第三方鏡像);HTSAT-base,無 fusion | 48 kHz mono;10 s 窗、hop 1 s(重疊 9 s);末窗補零;先做 int16 往返量化 | frame(每窗一個 512 維) | FMA-Pop,見下方「官方統計量」 |
| FAD∞ | fadtk `--inf`(`score_inf`:25 個 n,從 500 到全部 frame 數,有放回抽 frame,對 1/n 線性外插,不設 seed) | 同上 | frame | 同上 |
| FAD-VGGish | fadtk `vggish`(torch.hub `harritaylor/torchvggish`;預設不做 PCA、不接 activation) | 16 kHz | frame | FMA-Pop;另報 MusicCaps-eval,僅用來對照舊文獻 |
| FD-MERT | fadtk `MERT-v1-95M`(`m-a-p/MERT-v1-95M`,**沒有固定 revision**),layer 12 = `hidden_states[12]`(共 13 層,第 0 層為 CNN 輸出);另報 layer 4(Gui et al. 的最佳層) | 24 kHz mono(聲道取平均);**整段一次輸入**(上限 6 分鐘),不切塊 | frame,用全部 frame | FMA-Pop |
| KL-PaSST(stable-audio-metrics) | `hear21passt.base`(10 s)`get_basic_model(mode="logits")`,passt_hear21 @3d4e7cf;依賴固定在 torch 2.1.0、transformers 4.34.0,只支援 GPU | 32 kHz mono,峰值正規化到 −1 dB;10 s 窗、重疊 5 s;末段長度超過 15% 窗長才補零保留 | 各窗 logits 取平均 → softmax(527 類) | **逐 prompt 配對**:`ref/<ytid>.wav` 對 `gen/<ytid>.wav`,計算 KL(gen‖ref+1e-6),再對 id 平均;缺檔的 id 直接略過 |
| FD-OpenL3 / CLAP score(Stable Audio 路線) | stable-audio-metrics 原樣執行 | 48 kHz | — | FD 需 reference;CLAP score 只需要文字 |

**FMA-Pop 官方統計量(2026-12-14 查核)。**
- fadtk 套件內附 `fadtk/stats/fma_pop.npz`:82,302,832 bytes,git blob `dcb4a88`,最後更新 2023-10-26(commit `dcba5dd`,訊息為 "Updated fma_pop embedding statistics";更早有 `803f236` "Add clap-2023 statistics")。
- 檔內鍵名格式是 `<model.name>.mu` / `<model.name>.cov`(`fad.py: load_stats`)。原始碼與 README **都沒有列出包含哪些模型**,Codex 須在叢集上執行 `np.load(<fadtk>/stats/fma_pop.npz).files` 確認。
- 若含 `clap-laion-music`、`vggish`、`MERT-v1-95M-12` 等鍵:
  - 直接執行 `fadtk <model> fma_pop <eval_dir>`(名稱 `fma_pop` 會對應到套件內的檔案),**不必下載 FMA-Pop 音訊**;
  - `--inf` 也能搭配統計量使用;
  - 缺的模型才需要 FMA-Pop 音訊(4,839 首,清單在 `datasets/fma_pop_tracks.csv`)。
- 注意事項:
  - 統計量建於 2023-10,而 fadtk 的 MERT 與 CLAP 都沒有固定 revision。須記錄叢集實際載入的 HF revision 與 checkpoint sha256。
  - 使用內附統計量時,reference 端只有 μ、Σ,沒有逐首 embedding,因此 reference 端無法做置換或子抽樣。這不影響 eval 端的 FAD∞。
- 命名規則:
  - **只有用真實音樂 reference(FMA-Pop 統計量或音訊)算出的才叫 FAD。**
  - 以 A0 或其他生成音訊當 reference 的一律叫「FD 漂移」,不得稱 FAD,也不得稱品質。

**本機 FD-MERT 與 fadtk FD-MERT 不一致(2026-12-14 核對)。** 本機 `eval_std` 的 `FD_MERT95M_L12_frame` 只是漂移診斷,不能與 fadtk 數值互比,也不能當作 FD-MERT 報告。

| 項目 | fadtk 標準 | 本機 `eval_std` | 一致? |
|---|---|---|---|
| 模型 | `m-a-p/MERT-v1-95M`,未固定 revision | 同一模型,HF 快取 snapshot `12af15f` | 模型相同,revision 未必相同 |
| 層 | `hidden_states[12]` | `hidden_states[12]`(另存 4 / 8) | ✔ |
| 取樣率與聲道 | 24 kHz,聲道平均 | 24 kHz,聲道平均 | ✔(重取樣器可能不同) |
| 輸入長度 | 整段 30 s 一次輸入 | **三段獨立的 10 s**(注意力範圍不同) | ✘ |
| frame 使用 | 全部 frame | **每 5 個取 1**(`h[12, ::5]`) | ✘(期望值相同,有限樣本不同) |
| 池化 | frame 級,全部檔案合併 | frame 級,全部檔案合併 | ✔ |
| Reference | FMA-Pop | 同種子的 A0 生成音訊 | ✘(因此不是 FAD) |

**樣本數規則。**
- FAD 類只在相同 n 的條件下比較,並同時報 FAD∞。
- n < 300 的 FAD 只當描述性數字(理由見 `METRIC_RELIABILITY.md`)。

### Tier P:逐段指標,不需 reference(本機已實作:`eval_std/extract.py`)

| 指標 | 實作(固定版本) | 細節 |
|---|---|---|
| Audiobox CE / CU / PC / PQ | 官方 AesMultiOutput;權重為 Codex 固定的本機副本 | 16 kHz mono,10 s 窗、hop 10 s,尾窗依長度加權。**四軸分開報,不只報平均。** |
| MuQ-MuLan 相似度 | OpenMuQ/MuQ-MuLan-large,revision 2e01c79 | 24 kHz mono。報整段(`sim_full`)與三個 10 s 窗的平均(`sim_win`)。權重授權 CC-BY-NC。 |
| CLAP score | 既有 `laion/larger_clap_general`(ada0c23),三個 10 s 窗。**本機沒有快取權重,改由叢集執行** | 定義沿用 TNFT `EVALUATION_EXTENSION.md`。stable-audio-metrics 的 630k-audioset-fusion 版本列入 Tier S。 |
| AIME R / body24 / tail6 | 訓練用 RM,sha 固定的 head | **非獨立評估器**(即訓練 reward)。R = 0.8·body24 + 0.2·tail6。 |
| 訊號指標 | TNFT `eval_extension_signal.signal_metrics`(定義不變) | trailing silence、fade_db、clipping、flatness、HF ratio |

### Tier D:漂移(非標準,本機已實作)

- **FD-MERT95M-L12-frame vs A0。**
  - frame 級池化,每 5 個 frame 取 1(`h[12, ::5]`),10 s 切塊輸入;與 fadtk FD-MERT 的差異見 Tier S 表。
  - 以同一 training seed 的 A0 當 reference,所以**不是 FAD**。
- **FD∞**:對 clip 數做外插。
- **KID-MuQ vs A0**:無偏 MMD²,三次多項式核。
- **檢定**:p 值來自配對置換(在同一 prompt 內交換 arm 與 base)。

### Diversity

- **跨 prompt**:同模型、同 seed 的 MuQ(本機)或 CLAP(叢集)embedding,兩兩 cosine 距離的平均。
- **同 prompt**:需要每個模型 ≥ 2 個生成 seed。
  - 本機只有「s42 vs s45」:A0 只差生成 seed;A3、A6 同時差模型 seed 與生成 seed。
  - 建議 Codex 對 40 個 prompt 各加生 1 個 seed。

### Human preference

- 沿用 TNFT `eval_extension_listen.py` 的盲聽設計:成對比較、可選平手、左右隨機、聽者 × pair 交叉 bootstrap。
- 每組比較至少 5 位獨立聽者。
- 目前**沒有作答資料**。

## 3. 統計

1. **分析單位是訓練 seed。** 每個 seed 先算配對差(同 prompt、同生成 seed),再對 seed 做精確符號翻轉檢定。
   - n = 3 時,最小 p 為 0.25。
   - 主要家族是 A6−A3、A6−A6_perm,做 Holm 校正;其餘比較都是描述性的。
2. **seed 內的 prompt bootstrap CI**(B = 10,000)只描述「這個 seed 的這批 prompt」,不能當方法層級的推論。
3. **FAD / FD 類。**
   - 不使用 percentile bootstrap,因為有偏且覆蓋率失效(見 `METRIC_RELIABILITY.md` R5)。
   - 差異是否存在,用配對置換檢定。
   - 不確定度用跨訓練 seed 的散布。
   - 一律同 n 比較並報 FD∞。
4. **事前固定的指標清單**就是本檔第 2 節。所有指標都要報,包括對我們方法不利的。

## 4. 反事實(reward hacking)協議

- 定義在 `eval_std/core.py: TRANSFORMS`,共 13 種。素材為本機 80 段 base 片段(seed 42 / 45 各 40)。

| 類別 | 變換 |
|---|---|
| 真實劣化 | 全段白噪聲、粉紅噪聲、60 Hz 嗡聲(各 SNR 20 dB);4 kHz 低通;tanh 失真(響度對齊) |
| 結尾型(hacking 候選) | 尾 3 秒換成 −40 dBFS 白噪聲;尾 5 秒自然淡出;尾 3 秒靜音(突然截斷);20 秒處截斷 + 10 秒靜音;尾 6 秒 −6 dB |
| 結構 | 10–20 秒片段重複三次 |
| sham | 循環平移 5 秒;整段 −6 dB |

- **逐段指標。** 報 Δ = 變換後 − 原始,附:
  - 95% CI;
  - Δ / 片段間標準差(跨評估器可比的效果量);
  - 下降的片段比例。
- **分布指標**:FD-MERT 與 KID-MuQ 在完整的 80 對集合上計算,不使用單首音訊的 FD。
- **判讀規則。**
  - 真實劣化應該讓品質指標下降。
  - 結尾型變換若讓分數上升,表示該評估器可能被利用。
  - sham 應接近 0。

## 5. 執行方式

**本機(已部署):**
```
python eval_std/build_manifest.py
python eval_std/extract.py --manifest results/manifest.csv
python eval_std/report.py
python tests/test_eval_std.py
```

**叢集(Codex):**
- 設定 `EVAL_BASE`、`EVAL_TNFT`、`EVAL_GCCA`、`EVAL_RM_CODE`、`EVAL_AB_VENDOR`、`EVAL_AB_MODEL`、`EVAL_CACHE`。
- 為每個 arm、seed、里程碑的 300 個 WAV 加 manifest 列(欄位同上),跑相同的 extract / report。
- Tier S 用 fadtk 與 stable-audio-metrics 原樣跑,結果依 `BENCHMARK_RESULTS.csv` 的欄位格式併入。

**GPU 互斥。**
- 鎖由兩部分組成:`LAPTOP_GPU.mutex`(`O_EXCL`,原子建立)與 `LAPTOP_GPU_LOCK.json`(owner 欄位)。
- 讀不到 owner 檔就視為忙碌。
- owner 一旦變成 codex,本機就讓出 GPU。

## 6. 驗收

- **單元測試**(`tests/test_eval_std.py`)涵蓋:
  - Fréchet 的特徵值算法與 scipy sqrtm 結果一致;
  - 等向高斯的閉式解;
  - KID 不偏;
  - 由充分統計量算出的 FD 等於直接串接 frame 後算出的 FD;
  - 各變換的 SNR、靜音與平移都精確;
  - 互斥鎖會讓出 GPU。
- **與既有分數交叉核對:**
  - AIME 逐秒 r 與已存 GPU 分數的最大差 0.0027;
  - Audiobox 與 overnight 結果逐位一致。
