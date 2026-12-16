# HW3 評估資源重用盤點與外部 benchmark 計畫(2026-12-14 16:20;只盤點與規劃，尚未執行)

**範圍(依使用者 16:15 的確認):**
- HW3 只用來重用評估工具、MQAScore、合法參考資料，以及建立外部 benchmark。
- 不研究 ACE-Step 推論期方法(CFG、Attention Bias、prompt conditioning 都不做)。
- 生成模型與推論協議固定。

## 1. 找到的資源(不重新下載)
| 資源 | 位置 | 狀態 |
|---|---|---|
| 5367 首 MusicCaps 參考音檔(助教提供) | 筆電 `HW3/musiccaps-1.zip`(1.02 GB);ID 與 SHA 凍結在 `HW3/configs/musiccaps_reference.json` | 完整 |
| 參考音檔(叢集) | 叢集共用區的課程資料夾 | **只有 322 首**(62 MB),不是完整 5367 |
| LAION-CLAP `music_audioset_epoch_15_esc_90.14.pt` | 叢集上 Codex 的評估環境(唯讀) | 有 |
| PaSST(hear21passt;passt-s-f128-p16-s10-ap.476-swa.pt) | 叢集 torch hub cache;eval_std 有 hear21passt | 有 |
| VGGish 權重 | 叢集 torch hub cache;eval_std 已有 FD-VGG 結果 | 有 |
| MQAScore 模型(Qwen3-4B-Instruct-2507、music-flamingo-hf) | 叢集 HF cache | 有 |
| MQAScore / av-benchmark / CLAP / passt 程式碼 | 筆電 `HW3/vendor/` | 有 |
| MQAScore 環境(`.venv-mqascore`,`requirements-mqascore.txt`) | 叢集上**找不到** HW3 專案根目錄與 venv | 要重建 venv;權重不必下載 |

## 2. 授權與使用範圍
- **5367 首音檔:** 助教提供作課程評估用。
  - 音檔源自 YouTube,權利屬原上傳者。
  - **只做內部評估的 reference 統計，不推上 GitHub、不散布。**
- **MusicCaps caption:** CC BY-SA 4.0,引用時要標註。
- **公開邊界:** 公開結果只放聚合指標(FD、KL、MQAScore 平均與 CI),不放 clip id、caption 或音訊。

## 3. 協議(沿用 HW3,不改定義)
- **FD-VGG:** VGGish,16 kHz;reference 集 = 5367 首 MusicCaps。
- **KL-PaSST,兩種協議必須分開報告:**
  - **K1(HW3 正式):** 用原 caption 經 CLAP Top-1 檢索出的 MusicCaps reference。助教 10/29 確認。這不是真實配對。
  - **K2(真實配對):** prompt 本身就是 MusicCaps caption 時，用它自己的 clip。
    - 我們的 RL prompt 帶有 MusicCaps ytid(train.py 用 ytid 檢查洩漏),所以 K2 可行，前提是該 clip 在 5367 首內。
    - 要先統計覆蓋率。
- **MQAScore:** 沿用 HW3 的 Qwen tag extraction(`HW3/scripts/extract_mqa_tags.py`)與 Music Flamingo 流程。
  - 類別:genre、instrument、mood、rhythm_tempo、context,分開報告。
- **長度，兩種比較分開:**
  - (a) 10 秒共同長度(與 HW3 的 SAO 輸出可比);
  - (b) 30 秒原生任務(ACE-Step 的正式評估長度)。
  - 10 秒版從同一 30 秒音訊取固定視窗，不重新生成。
- **控制變因:** 同 prompt、同長度、同格式(WAV,同取樣率轉換)、同 reference 集、同評估器版本、同樣本數。
- **統計:** prompt bootstrap CI;多 seed;評估器敏感度(沿用 HW3 的 preprocess / KL reference 敏感度分析)。

## 4. 共同 benchmark 的列(只用已存在或正式實驗會產生的音訊)
- SAO Base 與 SAO Attention Bias:只用 HW3 既有輸出，作外部參考列。
  - HW3 的 100 個 test caption 不在我們的 prompt pool,所以只能在 K1 / FD 上做「不同 prompt 集」的描述性比較。
  - 要同 prompt 比較，需要新生成，不在本次範圍。
- ACE-Step Base(A0)、DDPO(A1)、NFT(A3)、Temporal NFT(A6)、BA-TNFT(R0A3 / R0A6):用 benchmark 與 factorial 面板的 WAV。

## 5. 不做的事
- 不用期末保留集調參。
- 不依歷史 benchmark 選最終方法(最終方法依 FACTORIAL_PREREG 的預先登記規則)。
- 不延伸 HW3 的生成演算法。
- 不影響正式 RL 實驗與預算。

## 6. 下一步與算力估計(需要時再提)
1. **K2 覆蓋率統計(CPU,幾分鐘):** dev prompt 的 ytid ∩ 5367 首 ID。
2. **參考統計:** 把 `musiccaps-1.zip` 傳到叢集私有目錄(內部傳輸，不從網路下載),在 CPU 上算 VGGish 與 PaSST 的 reference 統計並快取(CPU 數小時，或 GPU 約 15 分鐘)。
3. **MQAScore:** 在叢集重建 `.venv-mqascore`(只裝套件，權重用既有 cache)。
   - Music Flamingo 需要 GPU。依 HW3 紀錄估每首數秒,1000 首約 1 小時 GPU。
   - 這屬於評估用 GPU,要走唯一 controller,需要另外設計評估型 job 契約並取得核准。
   - **目前不提交。**
