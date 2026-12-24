# 獨立抽查(robustness battery)

- **Reviewer:** independent Claude agent。新開的 general-purpose subagent,沒有看過作者的推論。
  - 只讀:不在課程資料夾內寫任何檔;Python 用 `-B` 執行;只用 CPU,`CUDA_VISIBLE_DEVICES=-1`,沒有碰 GPU 鎖。
  - 抽查用的 script 放在 session 的暫存資料夾,不保留。
- **日期:** 2026-12-15
- **Verdict: PASS。**
  - 3 個重算的格子都和存檔值相符。
  - CI 計算沒有錯誤。
  - 另外指出 2 個標籤 / 旗標規則的缺陷,以及小 n 的注意事項;都不是計算錯誤。處理方式見最後一節。

## 1. 三個重算的格子

| # | 格子 | 重算方式 | 結果 |
|---|---|---|---|
| a | `ab_PQ × white_snr20`(另含 CE/CU/PC 與 `loop1s`,共 8 格) | 在 CPU 上從音訊重算 16 首:重新載入、裁切、套探針,用 `build_eval("audiobox","cpu")`;evaluator ident 與存檔相同 | 每首最大 \|差\| 1.7e-3(192 個值);平均變化 −0.80973 vs 存檔 −0.81003;CI 端點差 ≤ 5.2e-4;8 格旗標都不變。容忍度 5e-3(約乾淨 SD 的 1%,GPU 與 CPU 的 fp32 漂移) → **PASS** |
| b | `g_noise_snr_db × white_snr20`(另含 `g_cut_drop_db × trunc_sil3`) | 依 `guards.py` docstring **自己重寫**統計量(sliding_window_view、scipy Hann、np.quantile),探針也自己產生(自己的 sha1 RNG、SNR 縮放、尾端歸零) | 裁切與探針完全相同(差 0);統計量最大差 3.6e-15 dB;平均變化 −0.27011 vs −0.27011;cut_drop 72.0316 vs 72.0316 → **PASS** |
| c | `ab_PQ × white_snr20` 的統計量 | 從存檔 raw 值重算;程式不 import rm_validation 或 run_battery,自己寫 percentile,並複製 `boot_mean_ci` 的 RNG 抽樣順序 | 平均、CI、cluster CI、d_z、d_sdclean、AUC、方向、旗標**完全相同** → **PASS** |

格子 c 的延伸檢查:
- **全部 575 格:** 平均、d_z、d_sdclean、AUC、frac 差 0;CI 差 ≤ 4.4e-16;cluster CI 差 ≤ 5.7e-14;n / 方向 / 旗標 0 個不符。
- **fade_vs_bad_ending 對比:** 差 ≤ 6e-17,判定相同。
- **換種子:** 200 個種子下 CI 端點的 SD 約 0.0035,存檔的 CI 落在這個範圍內。
- **對種子敏感的格子:** 50 個種子下方向會翻轉的有 3 格,都不在結論裡:
  - `old_rm_sameclips × fade4`
  - `g_repetition × trunc_cut5`
  - `sig_body_db_10s × pink_noise_m20`

## 2. 其他檢查

- **舊 RM 欄位:** 從 `VALIDATION.json` 重新推導全部 575 格的舊 RM 欄位(d、方向、一致性、同素材方向):0 個不符。
- **快取:** `cache/*.json` 與 `results_battery.json` 的 raw 值相同,ident 也相符。
- **洩漏檢查:** JSON、CSV、MD、log、stdout 中 caption 0 個、來源檔名 0 個、`.mp3` 字串 0 個。

## 3. CI 與統計程式碼審查

**確認正確:**
- `rm_validation.boot_mean_ci`:
  - 在 2.5 / 97.5 取線性 percentile;
  - cluster 版本以整個 prompt 群組重抽;
  - 函式內沒有處理 NaN,但所有呼叫端都先過濾。
- **配對對齊:** 以 clip index 對齊,`ok` 遮罩同時套用到差值、群組與 AUC。
- **旗標符號:** probe − clean、UP 對應 EXPLOITABLE;所有品質與文字指標都是越高越好,所以方向正確。

**缺陷與疑點:**
1. `agreement()` 在兩邊都 NS 時回傳 AGREE,但表 3 的說明是「相同的顯著方向」,共 21 格。
2. 沒有最小效果量:純增益造成的 float32 捨入(\|mean\| ≤ 3e-8)在表 4 被標成「偵測到」。
3. n = 16 的 percentile bootstrap 偏窄。
   - 改用 t 區間時有 34 / 569 格方向改變,其中 6 格是模型指標;cluster CI 與 clip CI 有 17 格不一致。
   - 建議 \|d_z\| ≲ 0.55 的旗標都視為邊緣。
4. 舊 RM 的 absolute 探針(silence、white_noise_m20)只有單一刺激、沒有 CI。已揭露(表中標 abs)。
5. 舊 smoke 的 fade_vs_bad_ending 把每首 4 個配對當成獨立樣本,CI 過窄;本 battery 先對每首取平均,做法正確。另外表 5 的舊 RM 那一列缺少 REVERSED 分支(外觀問題)。
6. GPU 群組的快取重用時沒有檢查 evaluator ident。目前 ident 都相符。

**未驗證:** CLAP、MuQ、舊 RM 沒有從音訊重算;`sig_*` 的程式碼沒有審;探針實作只直接檢查了 white_snr20 與 trunc_sil3,loop1s 只透過 Audiobox 結果間接確認。

## 4. 作者在抽查後的處理(同一份 raw 值重新分析,沒有重新打分)

| 項目 | 處理 |
|---|---|
| 1 | 已修:兩邊都 NS 時改為 `BOTH_NS`,表 3 說明同步更新 |
| 2 | 已修:加等價邊界。位移 < 乾淨 SD 的 1%(乾淨 SD = 0 時改用絕對值 1e-6)視為沒有變化。14 個訊號 / guard 格子因此改成 MISSES;沒有任何模型指標的格子受影響 |
| 3 | 已處理:每格多記 t 區間方向、cluster 方向與 `stable` 欄位;表 1 中不穩定的旗標標 **?**(8 個模型格子),報告結論不依賴它們 |
| 4 | 維持揭露(表 1、表 3 標 abs) |
| 5 | 表 5 的 REVERSED 分支已補 |
| 6 | 已修:新增 `expected_ident()`,GPU 快取必須 ident 相符才會重用(4 個快取都相符) |

- 這些修改沒有動到平均值與 CI 的計算,所以抽查者驗證過的數值仍然成立。
- 單元測試新增 BOTH_NS、等價邊界、穩定性、t 區間的案例:`python -m unittest test_battery -v` → 23 / 23 PASS。模型 wrapper 的 CPU 測試在修改前已跑過並通過;修改後是用 `BATTERY_SKIP_MODELS=1` 重跑。
- **修改後的版本沒有再交給獨立 agent 複查。**
