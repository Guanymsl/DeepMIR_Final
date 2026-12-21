# 10 秒研究計畫(2026-12-15 meeting 後)

**狀態(2026-12-15 18:20):**
- 計畫、prompt 切分、10 秒生成程式已完成(本機)。
- Baseline 面板等叢集恢復連線後生成。實驗室叢集從約 16:10 起連不上。
- 新版 RM 尚未交付。
- 老師指定的三項必測指標名稱待確認。

## 1. 方向調整(12/15 meeting;同日修正為雙軌)
- **Track A(本目錄)= 10 秒正式期末專題：**A0 / A3 / A1 / Best-of-N。生成與訓練一律 10 秒。Temporal Credit 不納入本專題的主要模型比較。
- **Track B = 30 秒 Temporal DiffusionNFT 延伸研究：不暫停，完整收尾。**順序如下:
  1. M2 驗收(PD3A6 / M23A6);
  2. seed 46 DDPO;
  3. MQAScore;
  4. seed 42 R0-body factorial;
  5. 依預先登記規則決定 M2 是否加第二個 seed;
  6. 逐項判斷被擋住的項目是否還有獨立價值。

  兩軌使用各自的紀錄、RM、benchmark 與結論，不混用。
- **資源優先權:**新 RM 到達前,Track B 可使用合法閒置資源;新 RM 到達後,Track A 優先。
- **不變的規則:**
  - 單一 controller;
  - 獨立審查;
  - 預算上限 3765 GPU-min;
  - 最終保留集(frozen_candidate_list 第 301–600 個)凍結;
  - 不租卡。

## 2. 實驗組別

| 組別 | 內容 | 依賴新 RM | 狀態 |
|---|---|---|---|
| A0 | ACE-Step Baseline(acestep-v15-sft,原推論設定) | 否 | 待生成(叢集恢復後) |
| A3 | 標準 DiffusionNFT(整首 reward,無時間 credit) | 是 | 等新 RM |
| A1 | DDPO | 是 | 等新 RM |
| BoN | Best-of-N,N = 1 / 4 / 8 / 16,從 A0 的 16 個候選中選 | 選擇器需要 RM | 候選池可先生成;挑選等新 RM |

**公平性:**
- A3 與 A1 使用相同的 base、RM、prompt 切分、LoRA 架構(r8 / α8,q/k/v/o),以及相同的生成樣本預算。
- 兩者各自做學習率篩選，篩選只用 dev_screen。
- 正式比較時，所有組別使用：
  - 相同的 evaluation prompts、generation seeds 與推論設定;
  - **相同 GPU 型號**,預設 RTX 5070 Ti。

## 3. Prompt 切分與種子(`code/splits10.py`,測試 `code/test_splits10.py` 4/4 PASS)

| 切分 | 來源 | 數量 | 用途 |
|---|---|---|---|
| train | policy_train | 2663 | A3 / A1 訓練 rollout |
| dev_panel | gradient_eval,依既有 dev24 順序取前 20 個 | 20 | Baseline 面板、BoN 候選池、盲聽 |
| dev_screen | gradient_eval 其餘 | 220 | 學習率篩選、新 RM 驗證 |
| final_test | frozen_candidate_list 第 301–600 個 | 300 | **凍結、未開啟**;只在最終比較時、經使用者同意後使用一次 |

- **與 30 秒研究的關係:**dev_panel = 30 秒 dev24 面板的前 20 個 prompt,所以兩個研究可以對照。
- **種子規則:**`seed_for("study10s", example_id, k)`。
  - k = 0 是評估面板;
  - k = 0–15 是 BoN 候選池(k = 0 那一首與面板共用;BoN 的 N = 1 是 16 個候選的期望值，不是只看 k = 0);
  - 所有組別共用同一套種子。
- **檢查:**
  - train 與 dev 的 ytid 沒有重疊;
  - 程式拒絕載入 frozen_candidate_list。
- prompt id 清單只存在本機 `docs/SPLITS_MANIFEST.json`;公開版只放 sha256。

## 4. 10 秒 pipeline(`code/gen10.py`)
- 沿用正式推論設定(50 steps、shift 1.0、guidance 1.0、[Instrumental]),只把 duration 改成 10。
- 每首存：
  - 48 kHz WAV;
  - JSON:種子、GPU、舊 RM 逐秒分數(只作參考欄)、CLAP、訊號統計。
- 可續跑。同一輸出資料夾如果 GPU 型號、config 或 checkpoint 不同，程式會拒絕寫入。
- **已知 30 秒專用的地方**(正式評估腳本，不在本研究使用，也不修改):
  - holdout.py 的 duration == 30 分支;
  - evaluate_audiobox 的 `lane{N}_30s`;
  - 各報告腳本的 `len(r)==30`。
- **10 秒的差異:**
  - RM 正好 1 個 10 秒 chunk;
  - CLAP center 與 windows 相同;
  - credit bin 變 10 個;DDPO 也是 10 個 block。

## 5. 評估
- **老師指定三項必測指標：待確認名稱。** 確認前不省略、不替換。
  - 12/15 查找結果(eval agent):課程文件與團隊紀錄都沒有明寫期末專題的三項指標。唯一寫「必做三項」的是 HW3 規格 slide 4:FAD、CLAP、KL(must do),MQAScore 為 optional;slide 6 指定 av-benchmark(FD-VGG、KL-passt、CLAP),CLAP 用 music_audioset_epoch_15_esc_90.14.pt。
  - 目前最可能的候選:FD-VGGish、KL-PaSST、CLAP(HW3 music checkpoint)。這只是旁證，仍標「待確認」;三項都會計算，所以確認前後都不缺。
- 既有客觀評估器全部照跑，不改定義:
  - Audiobox PQ / CE / CU / PC;
  - LAION CLAP;
  - MuQ-MuLan;
  - 訊號統計(含結尾淡出);
  - 舊 AIME-MERT RM(參考)。
  - FAD(VGGish)原本取 20 秒曲目的中間 10 秒，對 10 秒 clip 需改為取整段(另列版本，不改標準版)。
- **統計:**同 prompt、同種子配對，用 bootstrap CI。
- **BoN:**計算 N 個候選子集的精確期望(移植自 `final_project/scripts/make_report.py` 的 `bon_weights`),並換算成「DDPO 相當於幾選一」。
- **真人盲聽:**沿用既有的匿名盲聽網站框架(`final_project/scripts/listen_*`,鑰匙與種子偏移保密)。
  - 每段改為 10 秒;
  - 比較 A0 / A3 / A1,隨機排列;
  - 可先記錄 label,之後做盲測。
  - 公開上線需使用者同意。

## 6. 新 RM 到達後的關卡(依序)
1. 相容性：輸入取樣率、長度、輸出形狀、sha256 記錄。
2. 分數分布：用 dev_panel 的 A0 候選池計算分布、重複性與極端值。
3. 偏好排序驗證：在 AIME 測試對上算 pairwise accuracy，並和既有 RM 比較。
4. 以上全部通過，才開始 A3 / A1 的學習率篩選與正式訓練。

## 7. 資源預算(GPU-min)

| 項目 | 估計 | 狀態 |
|---|---|---|
| 既有預約(30 秒研究，含已跑完) | 3640 / 上限 3765 | 不變 |
| A0 面板 20 首 × 10 秒 | 約 5 | 在剩餘 125 內 |
| BoN 候選池 20 × 16 = 320 首 × 10 秒 | 約 30–45 | 在剩餘 125 內 |
| A3 / A1 學習率篩選與正式訓練 | 待新 RM 後估算 | **需另行授權** |

- Track B 的既有項目照原計畫進行，不改為 HOLD(原 Phase 17 的全面 HOLD 已撤回，改為 Phase 17b)。
- 只有和已完成工作重複的項目，才會在逐項審查後擋下，並寫明理由。
- 若兩軌合計超出 3765,會整合成一次授權請求。

## 8. 待決事項
- 老師的三項必測指標名稱。
- 新 RM 交付時間與格式。
- 是否把 30 秒研究未用完的預約改撥給 10 秒研究的 A3 / A1 訓練。
- 盲聽網站公開上線的時間點。
