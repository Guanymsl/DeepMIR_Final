# Phase 3 規格逐項核對(組員原始規格 `PHASE3_SPEC_TEAMMATE.md`)

**核對時間：** 2026-12-21 13:24Z(21:24 台灣)。
**依據：** 遠端 controller `state.json` 與 `<EXPR4_ROOT>/ext/` 的實際檔案。live plan `c5e36596`(551 項)。
**原則：** 沒有停止或暫停任何實驗。

## 總結

- **原始規格的 GPU 工作已全部完成：** R0/R1/R2 × seed 42/43/44 的訓練、validation、正式 test 與統計都 PASS。
- **規格第 14 節的標準化產出尚未齊全：** 表 01、03–06,圖 03–07,以及 `final_report.md`。這些是純 CPU 後處理，原始資料都在，12/21 13:20Z 已派工產生(分支 `codex/p3-deliverables`)。
- **第 9 節要求的真人評測(圖 09 / 表 07)尚未開始。**

## 逐項

| 規格項目 | 狀態 | 實際內容 / 結果 | 剩餘時間 |
|---|---|---|---|
| §2 既有分支稽核 | 已完成 | `IMPLEMENTATION_P3.md` | — |
| §3 B0–B3 基準(重用、同卡重產生 test) | 已完成 | `P3_TEST_B0`、`P3_TEST_B123`;B2 test 數字與 Phase 1 一致 | — |
| §3 R0 / R1 / R2 訓練,s42,50 updates | 已完成 | S1–S3 PASS,LoRA 相對 drift ≈ 2e-4 | — |
| R0 / R1 / R2,s43 / s44(Amendment A4) | 已完成 | `P3X_*` 38 項全 PASS | — |
| §5 校準(200 首 train Base,ddof=0) | 已完成 | `P3_CAL/calibration.json` | — |
| §6 Stage 0 離線評估 | 已完成 | `offline_report.md`、`offline_reward_scores.csv`、表 02、圖 01/02。M3 對 6 kHz LPF +0.131、z_AB −0.517;hacking 樣本 R1 +0.99 / +1.11 | — |
| §9 smoke、分段 5→25→50、resume | 已完成 | 26a/26b(含 CAL/VALREF 修復重試) | — |
| §10 validation(Base, u10/20/25/30/40/50,raw 與 EMA) | 已完成(三個 seed) | `P3_RAWEMA_*`(s42)、`P3X_RAWEMA_*`(s43/s44) | — |
| §10 正式 test(100 prompts):EMA u50(主)、raw u50、validation 選點 | 已完成(三個 seed) | `P3_TEST_R*`、`P3X_TEST_R*_s43/_s44`;val 選點規則在看 test 之前就固定 | — |
| §10 統計:paired bootstrap CI、GQ | 已完成 | 每個 seed 的 9 個比較(vs Base):s42 只有 R0 EMA PASS(+0.0054,單 seed),其餘全 NONINF;s43、s44 各 9 個全 NONINF | — |
| 三 seed 彙整(A4 規則) | 已完成 | `P3_THREE_SEED_RESULTS_20261221.md`(見下) | — |
| 表 02 offline robustness | 已完成 | `tables/table02_offline_robustness.csv/.md` | — |
| 表 01 訓練設定 | 執行中(CPU 後處理) | 派工中 | 約 1–2 小時 |
| 表 03 validation metrics | 執行中(CPU 後處理) | 派工中 | 約 1–2 小時 |
| 表 04 final test(主表 EMA u50;副表 val 選點、raw) | 執行中(CPU 後處理) | 派工中 | 約 1–2 小時 |
| 表 05 paired deltas | 執行中(CPU 後處理) | 派工中 | 約 1–2 小時 |
| 表 06 compute budget | 執行中(CPU 後處理) | 派工中 | 約 1–2 小時 |
| 圖 01、02 | 已完成 | — | — |
| 圖 03–07(reward/品質曲線、穩定度、test、tradeoff) | 執行中 | `plot_results.py` 已支援，只差表格輸入 | 約 1–2 小時 |
| 圖 08 頻譜 | 部分完成 → 重畫中 | 目前只有 LPF 反應那一格;test 的 centroid/rolloff 會隨表 04 補上 | 約 1–2 小時 |
| §12 `final_report.md`、validation / test / per-sample CSV | 執行中 | 同一個派工 | 約 1–2 小時 |
| §10 真人評測(20 個預選 prompt,盲測) | 尚未開始 | 正式 test 音檔屬保留集，不能公開(見下節) | 依盲聽 session |
| 圖 09 / 表 07 真人偏好 | 受阻(等標註) | 規格明定沒有真實標註不得畫 | 依盲聽 session |
| 盲測 manifest 與私鑰 | 尚未開始 | 由盲聽 session 負責 | — |

## 三 seed 實際結果(EMA u50 為主權重)

- **EMA u50,ΔM3 vs Base(三 seed 平均 [範圍]):** R0 +0.0027 [+0.0003, +0.0054]、R1 +0.0023、R2 +0.0042。沒有一個達到 A4 的 replicated。
- **組間差異(R1 − R0、R2 − R0):** EMA u50 在任何指標都沒有 replicated 差異，在這個訓練預算下分不出 mean 與 min。
- **raw u50 三個 seed 都朝低通方向小幅移動(replicated):**
  - ΔM3:R0 +0.0140、R2 +0.0115;R1 未 replicated。
  - ΔFAD:+0.037 / +0.061 / +0.062。
  - centroid:−32.0 / −12.3 / −10.6 Hz。
  - 幅度約 Phase 2 的 1/100,遠在 FAD +0.50 界限內。組間 raw 比較未預註冊，只算 exploratory。
- **結論用語：** 非劣、無獨立改善;不是 equivalence,也不能說 ensemble 防止 hacking。

## Multi-Reward Ensemble 公開盲聽音檔

- **項目:** `P3D_EVD_s42`(wave 26k,12:47Z 部署，兩份獨立審查 ADOPT)。
  - 內容:R0/R1/R2 s42 的 EMA u50 與 raw u50,共 6 個 checkpoint,在 D100 dev set 生成。
  - 涵蓋 12 個公開盲聽 prompt,seed 與 5090 Base evd 相同。
  - GPU 時間約 20 分鐘。
- **目前狀態:** READY,但 priority 900(lane 0 最低)。依盲聽 session 的要求「只在 GPU 空閒時」才跑。
- **預估完成時間:** 約 12/23 晚到 12/25(台灣)。lane 0 目前有 11 項 READY(時限合計 13.8 h),另有 65 項等待中(時限合計 167 h,其中一部分有 gate 條件)。實際約為時限的 50–70%,而且會隨 P3E gate 結果變動。
- **無法直接提前的原因:**
  - 部署工具只允許新增項目，不能改既有項目的 priority。
  - 另建一個高優先的同內容項目，會違反「不得建立重複實驗」。
  - 若要提前，可行做法是經審查的 controller 變更(允許調整 priority),或由使用者同意例外。
- **與規格的差異:** 規格要 20 個預選 prompt;正式 test 音檔屬保留集不能公開，所以改用 12 個已公開的 dev prompt。這是另立的盲聽研究(S6+),只和同卡 Base 比較。

## 原規格以外(組員同意的延伸 P3E)

- **wave 26j 已部署。**
- **已完成:** 9 個 R0–R2 fork 全 PASS;`GATE_ENT_s42` OPEN。
- **R3 = Audiobox-only:** s42 / s43 S1–S3 PASS。
- **執行中:** R0/R1/R2 s42 的 S4(延長到 100 updates)。
- **READY:** R3 的 50-update test。
- **還沒有任何 P3E 結果。** 依 prereg 估計 lane 0 約 22–42 小時，大約 12/23 前後。
