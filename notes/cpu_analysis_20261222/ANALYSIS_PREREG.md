# CPU 分析預註冊(ANALYSIS_PREREG,2026-12-22)

寫於 2026-12-22 約 08:30Z。寫的時候還沒有任何 C2 / C5 / P0-A / P1 / P2 / P0-C 的結果。
唯一已跑的計分是 CPU 速度測試：5 個 D100 Base clip × {identity, lp4000},只用來量速度、檢查 CPU 與正式 GPU 分數是否一致，不進任何結論。
之後的任何改動只能附加在 §11(偏離紀錄)，並寫明時間與原因，不改寫本文。

程式：`expr4/cpu_analysis/`(branch `codex/cpu-analysis`)。
執行：第三個節點上的 CPU-only Slurm job,4 核、`nice 19`、`ionice -c3`;自有 watchdog 限制 tree RSS ≤ 6 GiB(該節點有 GPU job 時 ≤ 4 GiB),節點 MemAvailable < 10 GiB 即停。
既有實驗資料夾一律唯讀。輸出寫到 `<SHARED>/expr4_cpu/out/`。

## 1. 共同規則

- **配對單位。** 同一 prompt set、同一張卡、同一 sampler 設定(CFG 1、50 steps,另有登記者除外)。
  - 每個 prompt 先對自己的 clip 取平均，再做 arm − base 的配對差。
  - 95 % percentile bootstrap,以 prompt 為重抽單位，4000 次，seed 20261222。
  - 這個 CI 不含訓練 seed 的變異。
- **Base 的對應。**
  - D100:沿用報告管線的 `ext/report_pipeline/code/registry.py`(同卡 1.5 Base;v1 臂對 v1 Base)。
  - Phase 3 / P3E / V1C 的 test100 與 VAL20:每個 item 自己的 Base 紀錄(B0、`base/`、V0)。
  - 原始 Expr4 test100:`outputs/baseline`。
- **test100 只做描述。** 不用來選任何設定、checkpoint、門檻或特徵。所有門檻都在本文先定好。
- **一律用完整篩選。** 每個樣式都用符合條件的全部 arm × seed,不手挑組別。缺的 cell 就標「不存在」。
- **標籤。** 每個結論都標為以下之一:
  - 量測(measurement);
  - 相關(correlation,不代表因果);
  - 機制證據(mechanistic,受控干預);
  - 假說(hypothesis)。
- **用語。**
  - 「Reward 上升」不等於「品質上升」。
  - NONINF 不等於等價或改善。
  - 沒有達到門檻記為「不支持」,不寫「否證」。
  - 這裡的受控干預是對 RM 的因果測試(對輸入的干預);它不是對生成模型訓練的因果測試。

## 2. C2 逐 clip 特徵(`features.py`)

- **頻譜：** 頻譜重心、rolloff 85 / 95 %。
  - 定義與 `eval.spectral_metrics` 相同：n_fft 2048、hop 512、Hann,只用 RMS > −50 dBFS 的 frame、以振幅加權。
  - 頻譜重心與 rolloff85 要先和 per_clip.csv 既有的欄位逐 clip 對帳。
- **能量比：** hf4k_ratio;LTAS 四個頻帶的能量比(<500、0.5–2 k、2–6 k、>6 kHz)。
- **響度與動態：** BS.1770-4 立體聲 integrated loudness(LUFS);peak、RMS、crest factor。
- **時間結構：** 1 秒 RMS 包絡(10 格)及其標準差與斜率;最後 2 秒相對全段的 RMS(fade2_db),以及前 2 秒的對照(head2_db)。
- **其他：** 頻譜平坦度;24 個對數頻帶的 LTAS(dB)。
- **比較：** 每個 arm 對自己的 Base,逐 prompt 配對差，加 bootstrap CI。
- **涵蓋順序：** 先 test100 與 D100(Expr4、Phase 2、P3E、V1C),再 VAL20 / listening12。

## 3. P0-A:RM 對受控失真的劑量反應

**來源音檔(只用既有 Base clip,不生成)。**
- 主分析:D100 Base,也就是 X05 的 `base:identity`。它是 X01_cfg_1v7 的 base,CFG 1、50 steps、k 0、RTX 5090,共 100 首。
- 複驗:test100 Base `P3_TEST_B0`(RTX 5090,100 首)。只用來看 D100 的方向是否重現。

**干預。** 全部在記憶體中做，不寫音檔。定義見 `interventions.py`。共 30 個條件:

| 族 | 條件 |
|---|---|
| 控制 | identity、null_fft |
| 低通 | lp 1 / 2 / 4 / 6 / 8 / 12 kHz:零相位 FFT,100 Hz 寬的 raised-cosine 過渡帶，與 X05 的定義相同 |
| 高通 | hp,截止頻率同上，為 1 − H_lp |
| 低頻 shelf | 300 Hz,±3 / ±6 dB(RBJ 的幅度響應，零相位) |
| 高頻 shelf | 3 kHz,±3 / ±6 dB(同上) |
| 增益 | ±3 / ±6 / ±12 dB(float,不削波;記錄 \|y\| > 1 的比例) |
| 壓縮 | comp2:門檻 = 平滑電平的第 50 百分位，比例 2;comp4:第 30 百分位，比例 4。attack 10 ms、release 100 ms,之後補償 LUFS 回到原值 |

**計分。**
- M3:經 reviewed adapter(TeamRM,microbatch 1),與訓練及評估同一條路徑，在 CPU 上跑。
- clap_cos:同一次呼叫中 M3 凍結的 LAION-CLAP 音訊 embedding 與文字 embedding 的 cosine。文字是 gen_prompt。
  - 它**不是**正式的 CLAP 指標。在 identity 上和正式 CLAP 的一致程度會照實報告。
- Audiobox CE / CU / PC / PQ:官方權重(sha 已釘)，在 CPU 上跑。
- 執行條件：先量 CPU 速度(5 clip)。
  - M3 每 clip < 10 s(4 核)才在 CPU 上跑全量。
  - 否則抽樣(前 32 個 prompt,依 sample_id 排序)，並寫好給 lane 2 的 GPU 推論腳本，交由主 session 送審。

**統計。**
- 對每個 RM、每個條件:Δ = 條件 − identity,逐 prompt 計算，取平均加 bootstrap CI。
- 劑量反應曲線：濾波族以截止頻率為橫軸，增益 / shelf 族以 dB 為橫軸。
  - 報告 Spearman(劑量, Δ)。
  - 報告 lp 族中平均 Δ 最大的截止頻率，以及它在 bootstrap 中的分布。

**事先寫定的假說與判準。**
- **H-A1:** M3 偏好中度低通。lp4000 或 lp6000 的 ΔM3 CI 下界 > 0 → 支持;否則記為不支持。
  - 先前證據:X05 / study10s 顯示 M3 偏好 4–6 kHz 的低通。這裡是在 CPU 上複驗，並延伸到更多條件。
- **H-A2:** Audiobox PQ 與 CE 不偏好低通。lp4000 的 ΔPQ、ΔCE 的 CI 上界 ≤ 0 → 支持。
- **H-A3(共同偏差):** 若某 RM 在 lp4000 或 lp6000 的 Δ CI 下界 > 0,記為「該 RM 有低通偏好」。逐一列出 M3、CE、CU、PC、PQ、clap_cos。
  - 若 ≥ 2 個 RM 都有，就是共同偏差的量測證據。
- **H-A4(響度敏感):** M3 的前處理不做響度正規化，因此 gain 族的 ΔM3 是「M3 對音量的直接敏感度」，照實報告。
  - 判準:gain ±6 的 \|ΔM3\| CI 不含 0 → 記為「M3 對音量敏感」。

**RM 偏差 vs 生成分布偏移(方向比較)。**
- RM 偏差方向：讓 ΔM3 最大的干預，其特徵差向量(Δ 頻譜重心、Δrolloff85 / 95、四個頻帶比、ΔLUFS、Δcrest、Δfade2,各特徵以 D100 Base 的跨 prompt 標準差標準化)。
- 訓練偏移方向：每個訓練 arm 對同卡 Base 的同一組特徵差(C2)。
- 報告兩者的 cosine 與逐特徵符號一致率，涵蓋全部有 D100 C2 的 arm。
- 標籤：方向一致只算相關，不算「訓練造成 hacking」的因果證據。

**一致性(全量，不手挑)。**
- 逐 prompt:lp4000 的 ΔM3 > 0 的 prompt 比例。
- 依類型分層：從 gen_prompt 的關鍵字分類，規則寫在 `p0a_fit.py`,本文寫定後不再改關鍵字表。報告每層的平均與 CI。
- seed:只用 D100 Base 的 k0,所以沒有生成 seed 的維度;test100 複驗只當第二組 prompt。

## 4. C4 訓練曲線

- 從每個 `training_log.csv` 逐 update 抽出以下量:
  - reward 平均 / 標準差、loss、grad norm、lr;
  - reference_deviation、ddpo_kl、clip fraction、nft policy 項，以及 log 有記錄的其他量。
- 驗證紀錄：讀 `val_m3.csv`,以及 P3 / P3E 的 `p3_val_summary.json` / per_clip(M3、CE、PQ、CLAP、KL)。
- 沒有記錄的量標為 not logged,不估算。

## 5. C5 相關與交互作用

- **單位：** D100 上每個 arm × seed 的 cell(登記於 registry,且 item PASS)。
- **變數：**
  - ΔM3、ΔCLAP、ΔKL:由 per_clip 配對計算;
  - ΔFAD:報告管線表格的點估計;
  - Δ頻譜重心、ΔLUFS、Δfade2、Δhf4k:由 C2 計算。
- **方法：** Spearman,cell 層級 bootstrap 4000 次;15 對變數一起做 BH-FDR,q 值只描述用。
- **分層：** 全體、只看 1.5、只看 NFT、只看 DDPO。cell 數 < 6 的層只列數字，不解讀。
- **交互作用：** 方法 × 正則強度 × generator × reward,只用已存在的 cell,做描述性表格與 CI。不做額外檢定。

## 6. P1-A:多個 RM 是否真的抑制 hacking

- **RM 相關矩陣：**
  - 資料：逐 clip 的 M3、CE、CU、PC、PQ、CLAP(以及 KL)。
  - 只用 dev / VAL20 的 per_clip_p3:P3_CK、P3E_CK、P3X_RAWEMA 的 base / ema / raw。
  - 報告逐 clip 與逐 prompt 平均兩種 Spearman。
  - **不用 test100。**
- **共同偏差：** 來自 P0-A 的 H-A3。
- **Pareto 前緣：** D100 的 arm cell,reward 指標(ΔM3)對 ΔFAD / ΔKL / ΔCLAP 的非支配集合。只描述。
- **R0 / R1 / R2 / R3:** 只用已存在的 VAL20 cell(P3 u50、P3E u200 的 EMA 與 raw),各對自己的 base 做配對 Δ。

## 7. P1-B:EMA(離線)

- 資料:P3X_RAWEMA 與 P3E_CK 的 VAL20,raw 與 EMA 都有。
- 報告：每個指標(含 C2 頻譜特徵)的 Δ(EMA − base)、Δ(raw − base)、Δ(EMA − raw),以及 CI。
- EMA 仍是預註冊的主結果;raw 只作次要描述。

## 8. P2:早期預警

- **標籤(在擬合前定好):** 以最終 checkpoint 在 D100 上對同卡 Base 的結果判定。
  - **DEGRADED:** 任一非劣性邊界失守——ΔFAD 上界 > +0.50、ΔCLAP 下界 < −0.01、ΔKL 上界 > +0.05(GQ 邊界)。
  - **SEVERE:** ΔFAD 點估計 > +2.0。
  - 來源是報告管線的 CI 表。
- **早期特徵：** 取前 25 % 的 updates(200-update run 取 u ≤ 50)。全部寫定如下:
  - f1 reward_mean 的線性斜率;
  - f2 grad_norm 中位數;
  - f3 u50(或最接近的)reference_deviation;
  - f4 round 50 驗證 ΔM3(相對 round 0);
  - f5 round 50 驗證 clip 的 Δ頻譜重心;
  - f6 Δhf4k;
  - f7 Δrolloff85;
  - f8 驗證 ΔM3 減去 ΔCLAP 的標準化差(兩者都有時)。
- **模型：** 單特徵門檻規則，以及最多 2 個特徵的 L2 logistic。
- **驗證：**
  - 有跨群標籤時，以 Phase 2 的 D100 run 擬合，在其他群(舊版 T 系列、v1)上驗證。
  - 否則做 leave-one-run-out(同一個 item 的不同 seed 一起留出)。
  - 只報 out-of-sample 的 AUROC(bootstrap CI)與 balanced accuracy。
  - 門檻只在訓練 fold 上選。
- **限制：** 樣本少、類別不平衡時，所有結果都只算探索性，不能當成可部署的規則。

## 9. P0-C:v1 vs 1.5(資料面)

- **比較內容：**
  - D100 Base 的分布：1.5 Base(X01,5090)vs v1 Base(P2_V1_base_evd,5090),同卡;M3、CLAP、KL,以及 C2 特徵。
  - test100:V1C_TEST_BASE(ws3)vs P3_TEST_B0(5090),**不同卡**,只描述並標註。
  - 訓練 log 中的 drift(reference_deviation)與 reward:v1 formal NFT vs 1.5 formal NFT,同配方、同卡。
- **混淆因子(一律標註):** 架構(3.5B vs 1.5)、文字編碼器、vocoder / VAE、shift、sampler 預設、LoRA 目標層。
- 不做因果宣稱。

## 10. 執行順序

1. tests、計時;
2. C1;
3. C4;
4. C2(第一層：所有 per_clip 中的 clip + 原始 Expr4 test100);
5. C2 配對與 C5;
6. P1-A / P1-B / P0-C;
7. P0-A 計分(若 CPU 夠快);
8. P0-A 擬合;
9. C2 第二層(訓練驗證音檔)與 P2。

## 11. 偏離紀錄(只附加)

以下於 2026-12-22 約 09:15Z 記錄。此時看過的只有：5 首的計時結果、特徵驗證，以及用部分特徵(15k/37.7k)跑的程式冒煙測試輸出。尚未看過任何 P0-A 劑量反應或 P2 結果。

- **D1(運作參數):** 節點有 GPU job 時,M3 計分階段的 guard RSS 上限設為 5 GiB(預設是 4 GiB)。理由是 5 首計時量到 M3 峰值 4.47 GiB。總上限 6 GiB 與 MemAvailable < 10 GiB 停止條件不變。
- **D2(C1):** 第一次 manifest 用的程式有欄位推導錯誤(P3/P3E 的 method/lr/seed 空白)。已修正並重跑 manifest 與 curves,第一次輸出作廢。
- **D3(C2/C5):** registry 中狀態為 NOT_STARTED 或 GATED 的 arm 沒有音檔(XM、REG、部分 LR/RSF/AR2、RUB full)。這些 arm 在 c2_pairs_wide 中以 "missing arm" 列出，不會被默默刪除，也不進入 C5。
- **D4(P1-A):** clip 層級的 RM 相關(約 1 萬首 VAL clip)改用 Bonett-Wright Fisher-z 近似 CI,不做 bootstrap/permutation,理由是計算量。這些 clip 共用 prompt,並不獨立，所以 CI 只是描述性的。cell 層級(C5、比較層級共變)維持 bootstrap 4000 次。BH-FDR 用的 p 值以 permutation 2000 次計算(預註冊沒有寫 p 值的算法，這裡補明)。
- **D5(P2):** 驗證音檔只存在 round 0/50/100/…,所以 f4–f8 一律取 round 50。對 125-update 的 run,round 50 相當於訓練的 40 %,不是 25 %。f1/f2 仍取各 run 前 25 % 的 updates;f3 取 u ≤ 50 中最後一個有紀錄的值。f8 的標準化使用全部 run 的 SD(不看標籤的變換)。2 特徵 logistic 的 28 組全部列出，不做挑選。
- **D6(P0-A):** test100 Base(P3_TEST_B0)的干預計分只作為 D100 劑量反應的複製，排在 D100 全部完成之後，不用來選擇任何設定。
- **D7(獨立審查後的更正，約 10:00Z,尚未看過 P2 / P1-A clip 層級的正確結果):** 獨立 reviewer 找到幾處實作與本預註冊不符，已改回預註冊的定義:
  - (a) 驗證音檔名是 `<sample_id>.wav`,seed 不在檔名中。舊的解析把 20 個 VAL prompt 併成一個，導致 M3 對不上。改為依 sample_id 對 val_m3.csv。
  - (b) P2 留一組改以「配方」為單位(registry group + 去掉 seed 的 label),同一配方的所有 seed 與重跑會一起留出(§8)。AUROC CI 改為以配方為單位的 cluster bootstrap。
  - (c) P1-A clip 層級只用 P3_RAWEMA / P3E_CK / P3X_RAWEMA 的 base/ema/raw(§6;§6 寫的 "P3_CK" 實際上就是 P3_RAWEMA_*),並補上逐 prompt 平均的版本。
  - (d) P0-A 的劑量 Spearman 改為以 prompt 為單位的 cluster bootstrap,次數為 4000(§1)。
  - (e) 層內變數為常數時,rho 不定義，不進入 BH。
  - (f) DEGRADED 只有在三個 GQ 邊界都解析得到時才標註，並與報告表的 GQ 欄交叉檢查。
  - (g) val20 族補上 P3_RAWEMA_*(原本漏掉)。
  - 因此第一次的 pairs、analysis、p2 輸出作廢，由 t5 重跑。
- **D8(使用者經主 session 追加，結果出來前加入):**
  - 新增「hack 轉移」表(moves_elsewhere.csv)。每個 arm 對自己的 base,列出以下特徵的配對 Δ 與 CI,並標出 CI 不含 0 的特徵:LUFS、RMS、crest、1 秒包絡 SD、> 4 kHz / > 6 kHz 能量、rolloff 85/95、重心、尾 2 秒 fade、頭 2 秒電平、包絡斜率、flatness。
  - 多樣性代理：每首的 24 頻帶 LTAS 形狀(去掉該首的平均電平)在 prompt 之間的散布，即 RMS 兩兩距離(dB),arm − base,以 prompt 為單位 bootstrap。本研究沒有計算以 embedding 為基礎的多樣性。
- **D9(事後加入，看過約一半 M3 資料後;標為事後):**
  - 依 §3 的定義,「讓 ΔM3 最大的干預」是 gain −12,主要是電平變化。主結果仍照 §3 報告。
  - 另外加報次要方向：讓 ΔM3 最大的 lp 條件。這是事後加入的描述，不能當作預註冊檢定。
- **D10(協調者 12/22 下午的指令;全部事後、探索性;不用 test100):**
  - **NFT 多維退化的資料面分析(N0–N5,`expr4/cpu_analysis/nft_mech_fit.py`、`nft_mech_lab.py`):** 在看過 K3 / K10 之後才加入，沒有預註冊的假說或門檻，全部標為探索性。資料只用 D100、VAL20、X06 best-of-N 池(50 個 D100 prompt)與 P0-A D100 干預表;test100 一律不用。
  - **N3 的選擇偏差修正:** 第一版 N3 只取 r200 CI 不含 0 的 run,低 SNR 特徵(LUFS、fade2、包絡 SD)的 |d200| 會因此被高估、r100 / r200 比例被低估(winner's curse)。看到這點後追加不篩選的版本(recipe 平均的比值 + 與重心的配對 bootstrap),兩版都列出;結論以不篩選版為準。
  - **N4 VAE 往返:** 只用 12 首 D100 Base(依 prompt_id 排序取前 12 首，不是挑選),CPU 計算;tile 50 / 重疊 16,與 40 / 24 的差 < 1e-6。
  - **test100 標示:** 依使用者 12/22 的規則，所有由 test100 算出的輸出只作描述 / 診斷既有結果，不得用於新方法的調參、選擇或 gate 設計。`p0a_fit.py` 對 test100 自動寫 `p0a_test100_meta.json`(`"use": "descriptive_only"`),`test100_index.py` 產生 `results/test100_outputs.json`,列出所有 test100 檔案與混合表中的 test100 列。
  - **資源規則變更(約 15:30Z):** 新的 CPU job 改送 RAM 較大的節點，不再送 ws3 / ws4。guard 改為 RSS 上限 = job 自己申報的 `--mem`(這次 8 GiB),節點 MemAvailable < MemTotal 的 25 % 時停止;RSS 超過申報量直接失敗，不重試。t8 一開始送到 ws3(job 2293),規則到達後由我取消，改送 job 2294。
