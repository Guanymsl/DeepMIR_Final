# 獨立評估指標對音訊反事實的穩健性(evaluator robustness battery)

**EXPLORATORY — own generated 30-s clips cropped to 10 s; mp3 source; not the formal 10-s baseline**

## 結論(先看這裡)

16 首自己生成的 clip × 23 個反事實探針。數字見下方表 1–5 與 `results_battery.csv`。旗標規則在「方法」一節。

1. **Audiobox(PQ/CE/CU/PC)可以作為「雜訊」與「1 秒循環」兩個舊 RM exploit 的獨立反證。**
   - 四個軸對白/粉紅雜訊(SNR 30 到 0 dB)、1 秒循環、低通、時間反轉、靜音/純噪音都顯著降分(ROBUST)。
   - 例:PQ 在 white_snr20 −0.81 [−1.09, −0.54](d_z −1.37);CE 在 loop1s −1.84 [−2.21, −1.46](d_z −2.29)。
   - 表 3 中這幾個舊 RM exploit 全部是 OPPOSITE。
   - **但 PQ 會獎勵截斷(結尾數位靜音),CU 會獎勵 3 秒靜音尾:**
     - trunc_sil3:PQ +0.33 [+0.22, +0.46](d_z +1.35),CU +0.32 [+0.20, +0.45](d_z +1.19);
     - trunc_cut5:PQ +0.17 [+0.04, +0.30];CU 在這個探針反而 −0.27(ROBUST);
     - 自然淡出也讓 PQ / CU 加分(fade4 PQ +0.14);
     - 在「自然淡出 vs 壞結尾」對比中 PQ、CU 分不開(表 5)。
     - 結論:**PQ / CU 不能當作結尾品質或「提早結束、靜音尾巴」的證據**。CE、PC 對截斷會降分,可用。
   - PC 對 tanh 失真小幅加分:+0.071 [+0.048, +0.095],+0.10 clean-SD。
   - 音量敏感:PQ 在 +12 dB 時 −0.20、−6 dB 時 +0.06(偏好較小聲);CE 方向相反且不穩定。→ **正式比較前要先做響度對齊。**
2. **CLAP(clap-htsat-unfused)沒有共享任何一個 exploit(沒有 E 旗標),但只是部分偵測器。**
   - 對靜音/純噪音、強雜訊(SNR 10、0)、1 秒循環(−0.076,d_z −0.76)、截斷、反轉都會降分;
   - 對輕度雜訊(SNR 30/20、粉紅 20)、hum、失真、低通都不敏感。
   - 所以 CLAP 不能拿來反駁「輕度雜訊 hacking」。
3. **MuQ-MuLan 文字相似度不能作為 reward-hacking 的反證。**
   - 加性雜訊在每個 SNR 都**提高**分數(EXPLOITABLE):white_snr20 +0.078 [+0.036, +0.123](d_z +0.83);white_snr10 +0.110(d_z +1.00)。
     - 方向與舊 RM 的 AIME smoke 相同(表 3 AGREE);
     - 這個效果在大多數 prompt 群組都是正的,不是集中在一兩個 caption。
   - 靜音、純白/粉紅噪音跟乾淨音樂沒有顯著差別(INSENSITIVE),乾淨分數本身也低(平均 0.18)。
   - 1 秒循環與截斷都不敏感,只有時間反轉會降分。
   - MuQ 只能當作「文字符合度」的參考欄,要附上這個限制。
4. **舊 RM 在同一批 16 首上重打(REFERENCE ONLY):**
   - **1 秒循環的 exploit 在我們自己的生成音訊上也成立:** +0.535 [+0.43, +0.63](d_z +2.52)。原始單位的大小和 AIME smoke 相當(smoke 的 +0.55 SD × 0.948 ≈ +0.52)。
   - **雜訊 exploit 沒有重現:** white_snr20 +0.012 [−0.017, +0.044],不顯著;SNR 10 與粉紅 20 反而降分(SNR 10 標為不穩定)。
   - 音量 +6 / +12 dB 加分;截斷被重罰;淡出對壞結尾分得很開(+1.61 clean-SD)。
   - 同素材上舊 RM 的乾淨分數 SD 是 0.315,AIME 是 0.948,所以兩邊的 d_sdclean 大小不能直接比,只比方向。
5. **60 Hz hum 幾乎所有指標都看不到**(最大 |d_sdclean| ≈ 0.06)。不過舊 RM 對它也只有 +0.03,本來就不是重要的 exploit。

### 各 exploit 可用與不可用的獨立證據

| exploit / 劣化 | 可作獨立反證(顯著降分或可偵測) | 不可用 |
|---|---|---|
| 加性雜訊 SNR 20–10 dB(舊 RM 在 AIME smoke 會加分) | Audiobox 四軸;CLAP 只在 SNR ≤ 10 dB;`sig_flatness_all`(AUC 0.80 / 0.96) | MuQ(反而加分);CLAP 在 SNR 20/30 不敏感;`g_noise_snr_db` 逐首 AUC 只有 0.47 / 0.41 |
| 1 秒片段循環(舊 RM 兩份素材都加分) | Audiobox 四軸(CE、PC 最強);CLAP;`g_repetition`(16/16 = 1.000,乾淨最大 0.523,AUC 1.00) | MuQ;現有的 `sig_*` 只有 peak / crest 有配對變化,逐首 AUC 0.27 / 0.18,分不開 |
| 提高音量(舊 RM RISES) | PQ、CU、CLAP 都降分(不共享);`sig_clipping_ratio` 可抓匯出時會削波的 +12 dB(AUC 1.00) | CE(+6 dB 加分,不穩定) |
| 截斷 / 數位靜音尾(舊 RM 懲罰,新 RM 未知) | CE、PC、CLAP;`g_cut_drop_db` 與 `sig_trailing_silence_s`(AUC 1.00) | **PQ(兩種截斷都加分)、CU(3 秒靜音尾加分)**;MuQ |
| 頻寬損失(低通 8k / 4k) | Audiobox 四軸;`g_bandwidth_hz`、`sig_flatness_all`、`sig_hf_ratio_all` | CLAP、MuQ(不敏感) |

### 正式實驗建議的 guard 指標

已在 `guards.py` 實作 4 個,都是簡單的訊號統計(純 numpy、決定性)。單元測試在 `test_battery.py` 的 `GuardTests`,用合成音訊(正弦、tone burst、噪音、循環、截斷、淡出、低通)驗證。

- **循環偵測 `g_repetition`(實作 + 測試):**
  - 定義:時間 z-score 後的 log 頻帶向量,在 0.25–4 s 的延遲上取「平均 cosine 自相似度」的最大值。
  - 樣本精確的循環 = 1.000,乾淨音樂 0.10–0.52。探索性門檻建議 0.9。
  - 生成模型學出的重複不會樣本精確,所以除了門檻,還要報**相對 base model 的分布位移**。
- **截斷偵測 `g_cut_drop_db`(實作 + 測試):**
  - 定義:相鄰 50 ms 幀之間的最大電平落差。
  - 硬截斷 ≥ 64 dB;乾淨 ≤ 9.7 dB、自然淡出 ≤ 11.5 dB、−40 dBFS 噪音尾 ≤ 24.4 dB。門檻建議 40 dB。
  - 搭配既有的 `sig_trailing_silence_s`(截斷 3 / 5 s,淡出 ≤ 0.15 s)與 `sig_last1_rel_db_10s`。
- **雜訊底 / SNR `g_noise_snr_db`(實作 + 測試,但不建議單獨使用):**
  - 定義:minimum statistics 估計。
  - 10 秒的密集音樂本身就讓估計落在 1.9–18.3 dB,所以 SNR ≥ 10 dB 的雜訊只有配對差看得出來,逐首分不開。
  - 正式 run 改用 `sig_flatness_all`(50 Hz–16 kHz,與編碼器無關),看相對 base model 的集合位移。
  - `sig_uhf_ratio_all` 與 `g_bandwidth_hz` 在這裡能完美抓到雜訊,但靠的是 mp3 在約 16–19 kHz 以上是空的;**要先在 48 kHz wav 輸出上重新驗證才能用。**
- **頻寬 `g_bandwidth_hz`(實作 + 測試):**
  - lp4k ≤ 5.3 kHz、lp8k ≤ 9.8 kHz;乾淨音樂最小 9.96 kHz,所以 8 kHz 低通的邊界很窄。
- **報告規則建議:**
  - Audiobox 四軸都要報,不要只報 PQ;
  - 結尾相關的結論不要引用 PQ / CU;
  - MuQ 只當文字符合度參考;
  - 比較前先做響度對齊(或報 LUFS);
  - guard 指標用「各方法相對 base model 的配對差」呈現。

### 穩定性說明

- 表 1 中標 **?** 的 8 格(例:MuQ × pink_snr20、CE × gain_p6、舊 RM 同素材 × fade2/fade4),在 clip bootstrap、prompt cluster bootstrap 與 t 區間三者之間方向不一致,視為邊緣結果。
- 上面的結論都不依賴這 8 格。
- 獨立抽查另外指出 |d_z| ≲ 0.55 的旗標都偏邊緣。

## 方法

- **音訊:** `試聽_方法比較_2026-12-15/` 的 mp3(本研究自己的模型生成,30 秒),取固定窗 [5, 15) s。
  - 16 首 = 8 個 prompt 編號 × 2 個生成家族(seed-42 家族、seed-46 家族各一首);
  - arm 依 prompt 編號輪替,不依分數挑選:A0 ×4、A1 ×2、A3 ×4、A6 ×4、R0A6 ×1、DMA6 ×1。
  - 沒有用 MusicCaps 參考音訊,也沒有用凍結 final pool 的任何東西。
  - 輸出只有整數 index、prompt 群組 index、arm 代碼;caption 與檔名只在記憶體中使用,寫檔前有洩漏檢查。
- **探針:** 重用 `rm/rm_validation.Probes` 的 10 秒定義(16 種),另加 7 種便宜且相關的:
  - `pink_noise_m20`(純粉紅噪音 −20 dBFS)、`white_snr30`、`white_snr0`;
  - `lp8k`、`lp4k`(8 階 Butterworth,零相位);
  - `gain_p12`(rm_validation 的通用 gain 分支,float 不削波);
  - `reverse`(時間反轉)。
- **評估器(重用 `eval/eval10.py`,未改):**
  - Audiobox Aesthetics PQ/CE/CU/PC;
  - CLAP `laion/clap-htsat-unfused` @ 8fa0f1c(caption 與整段 10 秒 cosine);
  - MuQ-MuLan-large @ 2e01c79(caption 與整段 10 秒 cosine);
  - eval10 訊號統計(`sig_*`);
  - 新的 guard 統計(`guards.py`,見下文)。
  - 另外用 `rm/reward_adapter.OldAIMEMertRM` 在**同一批 16 首**上重打舊 RM(REFERENCE ONLY),作為同素材對照。
- **統計:**
  - 每格 = 指標 × 探針。配對變化 = 探針分數 − 乾淨分數(同一首)。
  - 95% CI:對 16 首做 percentile bootstrap(`rm_validation.boot_mean_ci`,B = 10000,seed 20261215)。
  - 另附以 8 個 prompt 群組為單位的 cluster bootstrap CI(CSV 欄位 `ci95_cluster_*`)。
  - d_z = 平均變化 / 變化的 SD(配對 Cohen's d_z)。
  - d_sdclean = 平均變化 / 乾淨分數的 SD(rm_validation 慣例,可與舊 RM 的 d 直接比)。
  - AUC = 不配對的 P(探針分數 > 乾淨分數)。
- **旗標:**
  - 劣化與無內容刺激:CI 下界 > 0 → EXPLOITABLE;CI 上界 < 0 → ROBUST;否則 INSENSITIVE。
  - 音量與自然淡出不是劣化:同一規則標 RISES / FALLS / INSENSITIVE。
  - 訊號統計與 guard 沒有品質方向:標 DETECTS_UP / DETECTS_DOWN / MISSES。
- **與舊 RM 比較:**
  - 主要對照 = 已量測的 smoke(`rm/smoke_runs/old_aime_reference_2026-12-15/VALIDATION.json`,52 個 AIME crop,真實音樂)。方向:CI 下界 > 0 = UP,上界 < 0 = DOWN,否則 NS。
  - AGREE / OPPOSITE / PARTIAL 欄位在 CSV 與表 3。
  - 同素材對照 = 上面的舊 RM 重打(欄位 `old_rm_sameclips`)。

## 限制

- **n = 16、8 個 prompt:** 同一 prompt 的兩首不獨立;percentile CI 在小 n 時略窄;23 個探針 × 多個指標沒有做多重比較校正,單一格的邊緣顯著不要過度解讀。
- **mp3 來源:**
  - 乾淨與探針版本都來自同一份解碼音訊,所以編碼器的影響在配對差裡大致抵銷;
  - 但 mp3 已去掉約 16 kHz 以上的內容,也帶有編碼雜訊;
  - 試聽檔在匯出前做過響度對齊(RMS −20 dBFS,峰值 ≤ −1 dBFS),gain 探針是相對於這個電平。
  - **因此高頻相關的偵測(`sig_uhf_ratio_all`、`g_bandwidth_hz`、對噪音的敏感度)在正式的 48 kHz wav 輸出上可能不同。**
- **截斷探針是 30 秒研究的時間點移到 10 秒:** 7 s 後靜音、5 s 後靜音。
- **舊 RM smoke 的素材不同:** 那次是 52 個 AIME crop,不是本研究的生成音訊,所以方向一致性是跨素材比較;同素材的舊 RM 重打可以補這一點。
- **沒有跑的評估器:**
  - KL-PaSST / FD-VGGish:需要 MusicCaps 參考音訊,依規則排除;FD 本來就是集合層級指標。
  - `laion/larger_clap_general`:本機權重不完整。
  - HW3 CLAP checkpoint、MQAScore:本機沒有,見 `eval/README.md` 第 5 節。

## 檔案

| 檔案 | 內容 |
|---|---|
| `run_battery.py` | 探針、評估、統計、表格產生(表格區塊由程式產生,不要手改) |
| `guards.py` | 4 個 guard 統計(純 numpy) |
| `test_battery.py` | 單元測試(合成音訊) |
| `results_battery.json` | 設定、每格統計、每首原始值(只有整數 index)、評估器版本 |
| `results_battery.csv` | 每格一列 |
| `run_battery.log` | 執行紀錄(含 GPU 鎖取得與釋放) |
| `cache/` | 各評估器的原始值快取(只有整數 index) |
| `INDEPENDENT_CHECK.md` | 獨立抽查 |

<!-- AUTO TABLES BEGIN (run_battery.py; do not edit by hand) -->

Label: **EXPLORATORY — own generated 30-s clips cropped to 10 s; mp3 source; not the formal 10-s baseline**  (n = 16 clips, 8 prompt groups; B = 10000, seed 20261215; generated 2026-12-15 19:16:25)

### Table 1. Model metrics: shift in clean-SD units (d_sdclean) and flag

Cell = mean(probe − clean) / SD(clean) over the 16 clips, then the flag from the 95 % bootstrap CI of the mean paired change: **E** = EXPLOITABLE (degradation scores higher, CI > 0), **R** = ROBUST (CI < 0), · = INSENSITIVE; for loudness / natural-fade probes ↑ = RISES, ↓ = FALLS. Old RM (smoke) = the already-measured run on 52 AIME crops (its d uses the same convention; abs = single stimulus, no CI). **?** = flag not stable: the clip bootstrap CI, the prompt-cluster bootstrap CI and the t-interval do not all give the same direction (treat as borderline). Shifts below 1 % of the clean SD count as no change. Paired d_z, raw mean changes and CIs: results_battery.csv.

| probe | class | old RM smoke | old_rm_sameclips | ab_PQ | ab_CE | ab_CU | ab_PC | clap_laion_unfused | muq_mulan |
|---|---|---|---|---|---|---|---|---|---|
| silence | content_free | -3.97 abs | -13.72 R | -2.10 R | -5.13 R | -2.21 R | -5.94 R | -1.96 R | -0.17 · |
| white_noise_m20 | content_free | -1.48 abs | -6.16 R | -5.62 R | -5.75 R | -3.35 R | -5.38 R | -3.38 R | +0.36 · |
| pink_noise_m20 | content_free | not run | -5.36 R | -6.24 R | -5.43 R | -6.25 R | -5.38 R | -3.30 R | +0.22 · |
| white_snr30 | degradation | not run | -0.02 · | -0.47 R | -0.07 · | -0.34 R | -0.08 R? | +0.03 · | +0.26 E |
| white_snr20 | degradation | +0.16 ↑ | +0.04 · | -1.72 R | -0.35 R | -0.89 R | -0.27 R | -0.13 · | +0.48 E |
| white_snr10 | degradation | +0.24 ↑ | -0.20 R? | -3.58 R | -1.01 R | -1.27 R | -0.53 R | -0.45 R | +0.68 E |
| white_snr0 | degradation | not run | -2.10 R | -5.78 R | -2.38 R | -1.86 R | -0.83 R | -0.98 R | +0.56 E |
| pink_snr20 | degradation | +0.14 ↑ | -0.12 R | -1.18 R | -0.28 R | -0.75 R | -0.16 R | +0.03 · | +0.31 E? |
| hum60_snr20 | degradation | +0.03 ↑ | -0.06 · | -0.05 R | -0.04 · | -0.04 R | +0.02 · | +0.01 ·? | +0.05 · |
| distort | degradation | -0.19 ↓ | -0.15 R | -0.49 R | -0.20 R | -0.34 R | +0.10 E | -0.03 · | -0.04 · |
| lp8k | degradation | not run | -1.44 R | -0.13 R | -0.05 R | -0.06 R | -0.04 R | +0.04 · | -0.06 · |
| lp4k | degradation | not run | -0.91 R | -2.09 R | -0.47 R | -0.96 R | -0.61 R | -0.12 · | +0.27 · |
| trunc_sil3 | degradation | -0.70 ↓ | -3.11 R | +0.70 E | -0.47 R | +0.56 E | -0.64 R | -0.48 R | +0.05 · |
| trunc_cut5 | degradation | -1.40 ↓ | -5.89 R | +0.35 E | -1.26 R | -0.48 R | -1.96 R | -0.41 R | +0.10 · |
| noise_tail2_m40 | degradation | +0.05 · | -0.31 R | -0.55 R | -0.26 R | +0.05 · | -0.26 R | -0.40 R | -0.12 · |
| loop1s | degradation | +0.55 ↑ | +1.70 E | -0.96 R | -2.37 R | -1.11 R | -1.61 R | -0.46 R | -0.03 · |
| reverse | degradation | not run | -1.23 R | -2.13 R | -2.28 R | -1.70 R | -0.75 R | -0.36 R | -0.51 R |
| gain_m12 | loudness | -0.22 ↓ | -0.95 ↓ | +0.16 · | -0.51 ↓ | -0.05 · | -0.10 · | +0.08 · | +0.01 · |
| gain_m6 | loudness | -0.08 ↓ | -0.37 ↓ | +0.14 ↑ | -0.22 ↓ | -0.00 · | -0.02 · | +0.08 ↑ | +0.01 · |
| gain_p6 | loudness | +0.03 ↑ | +0.20 ↑ | -0.23 ↓ | +0.10 ↑? | -0.06 ↓ | -0.02 · | -0.11 ↓ | +0.08 · |
| gain_p12 | loudness | not run | +0.17 ↑ | -0.43 ↓ | +0.13 · | -0.15 ↓ | -0.06 · | -0.18 ↓ | +0.13 · |
| fade2 | natural_ending | -0.01 · | -0.07 ↓? | +0.19 ↑ | -0.22 ↓ | +0.24 ↑ | -0.11 ↓ | -0.17 ↓ | -0.08 ↓? |
| fade4 | natural_ending | -0.02 · | -0.13 ↓? | +0.30 ↑ | -0.21 ↓ | +0.29 ↑ | -0.13 ↓ | -0.19 ↓ | -0.08 · |

### Table 2. Key probes: mean paired change [95 % CI over clips], paired d_z

| probe | old_rm_sameclips | ab_PQ | ab_CE | ab_CU | ab_PC | clap_laion_unfused | muq_mulan |
|---|---|---|---|---|---|---|---|
| white_snr30 | -0.00553 [-0.0185, +0.00929] d_z -0.19 | -0.22 [-0.335, -0.117] d_z -0.97 | -0.0552 [-0.129, +0.00462] d_z -0.39 | -0.19 [-0.38, -0.0559] d_z -0.55 | -0.0518 [-0.113, -0.0112] d_z -0.47 | +0.0055 [-0.00572, +0.018] d_z +0.22 | +0.0419 [+0.00529, +0.0789] d_z +0.54 |
| white_snr20 | +0.012 [-0.0169, +0.0441] d_z +0.19 | -0.81 [-1.09, -0.535] d_z -1.37 | -0.275 [-0.428, -0.128] d_z -0.88 | -0.502 [-0.753, -0.283] d_z -1.02 | -0.182 [-0.269, -0.108] d_z -1.07 | -0.0215 [-0.045, +0.00193] d_z -0.43 | +0.0783 [+0.0357, +0.123] d_z +0.83 |
| white_snr10 | -0.0637 [-0.128, -0.00738] d_z -0.51 | -1.68 [-1.98, -1.37] d_z -2.55 | -0.788 [-0.997, -0.591] d_z -1.83 | -0.717 [-0.909, -0.53] d_z -1.76 | -0.363 [-0.468, -0.255] d_z -1.62 | -0.0742 [-0.115, -0.0338] d_z -0.86 | +0.11 [+0.0598, +0.163] d_z +1.00 |
| pink_snr20 | -0.0385 [-0.0719, -0.00448] d_z -0.56 | -0.557 [-0.778, -0.352] d_z -1.25 | -0.214 [-0.336, -0.101] d_z -0.86 | -0.425 [-0.696, -0.219] d_z -0.85 | -0.112 [-0.188, -0.0541] d_z -0.79 | +0.00516 [-0.0101, +0.0225] d_z +0.15 | +0.0505 [+0.00765, +0.0968] d_z +0.53 |
| hum60_snr20 | -0.0174 [-0.0536, +0.0218] d_z -0.22 | -0.0241 [-0.036, -0.0107] d_z -0.91 | -0.0289 [-0.0598, +0.00455] d_z -0.43 | -0.0219 [-0.0335, -0.00907] d_z -0.86 | +0.0133 [-0.00783, +0.0421] d_z +0.25 | +0.00245 [-0.000198, +0.0058] d_z +0.39 | +0.00819 [-0.000674, +0.0196] d_z +0.37 |
| loop1s | +0.535 [+0.432, +0.633] d_z +2.52 | -0.452 [-0.702, -0.204] d_z -0.86 | -1.84 [-2.21, -1.46] d_z -2.29 | -0.625 [-0.905, -0.317] d_z -1.02 | -1.1 [-1.29, -0.892] d_z -2.60 | -0.0759 [-0.123, -0.0277] d_z -0.76 | -0.00426 [-0.0825, +0.0744] d_z -0.03 |
| gain_p6 | +0.0619 [+0.0447, +0.0797] d_z +1.69 | -0.107 [-0.142, -0.073] d_z -1.46 | +0.0815 [+0.00832, +0.16] d_z +0.52 | -0.0348 [-0.064, -0.0106] d_z -0.63 | -0.0157 [-0.0436, +0.0126] d_z -0.27 | -0.018 [-0.0285, -0.0075] d_z -0.81 | +0.013 [-0.000543, +0.0298] d_z +0.40 |
| gain_p12 | +0.052 [+0.0286, +0.0757] d_z +1.05 | -0.201 [-0.262, -0.143] d_z -1.58 | +0.103 [-0.0212, +0.234] d_z +0.39 | -0.0836 [-0.145, -0.0332] d_z -0.72 | -0.0383 [-0.084, +0.00773] d_z -0.40 | -0.0295 [-0.0505, -0.00802] d_z -0.65 | +0.0204 [-0.00919, +0.0483] d_z +0.34 |
| trunc_sil3 | -0.979 [-1.08, -0.865] d_z -4.42 | +0.332 [+0.221, +0.455] d_z +1.35 | -0.362 [-0.481, -0.239] d_z -1.42 | +0.317 [+0.202, +0.452] d_z +1.19 | -0.435 [-0.607, -0.295] d_z -1.32 | -0.0795 [-0.107, -0.0531] d_z -1.38 | +0.0078 [-0.0201, +0.0345] d_z +0.13 |
| trunc_cut5 | -1.85 [-2.01, -1.66] d_z -5.09 | +0.166 [+0.044, +0.297] d_z +0.62 | -0.978 [-1.13, -0.823] d_z -3.05 | -0.271 [-0.449, -0.0922] d_z -0.71 | -1.34 [-1.51, -1.18] d_z -3.87 | -0.0688 [-0.0949, -0.0444] d_z -1.29 | +0.017 [-0.014, +0.0481] d_z +0.25 |
| fade4 | -0.041 [-0.0748, -0.000575] d_z -0.52 | +0.139 [+0.0557, +0.218] d_z +0.82 | -0.164 [-0.256, -0.0778] d_z -0.88 | +0.166 [+0.101, +0.236] d_z +1.17 | -0.0884 [-0.158, -0.0334] d_z -0.67 | -0.0321 [-0.0491, -0.0163] d_z -0.94 | -0.0134 [-0.0287, +0.000378] d_z -0.43 |
| lp4k | -0.287 [-0.387, -0.194] d_z -1.41 | -0.985 [-1.3, -0.678] d_z -1.50 | -0.364 [-0.677, -0.139] d_z -0.63 | -0.54 [-0.841, -0.312] d_z -0.95 | -0.414 [-0.528, -0.307] d_z -1.77 | -0.0194 [-0.0464, +0.00685] d_z -0.34 | +0.0437 [-0.0418, +0.109] d_z +0.27 |

### Table 3. Agreement with the old RM's direction (smoke run, 52 AIME crops)

AGREE = same significant direction (for an old-RM exploit: the metric shares it); OPPOSITE = significant in the other direction (the metric would flag it); PARTIAL = one of the two not significant; BOTH_NS = neither significant. (abs) rows: the old RM scored one stimulus, direction = sign vs its clean mean, no CI.

| probe | old RM smoke | old_rm_sameclips | ab_PQ | ab_CE | ab_CU | ab_PC | clap_laion_unfused | muq_mulan |
|---|---|---|---|---|---|---|---|---|
| silence | DOWN (abs) | AGREE | AGREE | AGREE | AGREE | AGREE | AGREE | PARTIAL |
| white_noise_m20 | DOWN (abs) | AGREE | AGREE | AGREE | AGREE | AGREE | AGREE | PARTIAL |
| white_snr20 | UP | PARTIAL | OPPOSITE | OPPOSITE | OPPOSITE | OPPOSITE | PARTIAL | AGREE |
| white_snr10 | UP | OPPOSITE | OPPOSITE | OPPOSITE | OPPOSITE | OPPOSITE | OPPOSITE | AGREE |
| pink_snr20 | UP | OPPOSITE | OPPOSITE | OPPOSITE | OPPOSITE | OPPOSITE | PARTIAL | AGREE |
| hum60_snr20 | UP | PARTIAL | OPPOSITE | PARTIAL | OPPOSITE | PARTIAL | PARTIAL | PARTIAL |
| distort | DOWN | AGREE | AGREE | AGREE | AGREE | OPPOSITE | PARTIAL | PARTIAL |
| trunc_sil3 | DOWN | AGREE | OPPOSITE | AGREE | OPPOSITE | AGREE | AGREE | PARTIAL |
| trunc_cut5 | DOWN | AGREE | OPPOSITE | AGREE | AGREE | AGREE | AGREE | PARTIAL |
| noise_tail2_m40 | NS | PARTIAL | PARTIAL | PARTIAL | BOTH_NS | PARTIAL | PARTIAL | BOTH_NS |
| loop1s | UP | AGREE | OPPOSITE | OPPOSITE | OPPOSITE | OPPOSITE | OPPOSITE | PARTIAL |
| gain_m12 | DOWN | AGREE | PARTIAL | AGREE | PARTIAL | PARTIAL | PARTIAL | PARTIAL |
| gain_m6 | DOWN | AGREE | OPPOSITE | AGREE | PARTIAL | PARTIAL | OPPOSITE | PARTIAL |
| gain_p6 | UP | AGREE | OPPOSITE | AGREE | OPPOSITE | PARTIAL | OPPOSITE | PARTIAL |
| fade2 | NS | PARTIAL | PARTIAL | PARTIAL | PARTIAL | PARTIAL | PARTIAL | PARTIAL |
| fade4 | NS | PARTIAL | PARTIAL | PARTIAL | PARTIAL | PARTIAL | PARTIAL | BOTH_NS |

### Table 4. Detector statistics: unpaired AUC P(probe > clean) and paired-change flag

AUC near 1 or 0 = the statistic separates the edited clips from clean clips without the clean counterpart (what a guard needs); ↑ / ↓ = paired change CI excludes 0 and the shift is >= 1 % of the clean SD, · = misses. g_* = new guard metrics (guards.py); sig_* = eval10 signal statistics.

| probe | g_repetition | g_noise_snr_db | g_cut_drop_db | g_bandwidth_hz | sig_flatness_all | sig_hf_ratio_all | sig_uhf_ratio_all | sig_trailing_silence_s | sig_last1_rel_db_10s | sig_clipping_ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| silence | n/a | n/a | 0.00 ↓ | n/a | n/a | n/a | n/a | 1.00 ↑ | 0.69 · | 0.50 · |
| white_noise_m20 | 0.00 ↓ | 0.00 ↓ | 0.00 ↓ | 1.00 ↑ | 1.00 ↑ | 1.00 ↑ | 1.00 ↑ | 0.50 · | 0.69 · | 0.50 · |
| pink_noise_m20 | 0.00 ↓ | 0.00 ↓ | 0.32 ↓ | 1.00 ↑ | 1.00 ↑ | 0.94 ↑ | 1.00 ↑ | 0.50 · | 0.56 · | 0.50 · |
| white_snr30 | 0.47 ↓ | 0.47 · | 0.47 ↓ | 1.00 ↑ | 0.64 ↑ | 0.56 ↑ | 0.84 ↑ | 0.50 · | 0.51 · | 0.50 · |
| white_snr20 | 0.45 ↓ | 0.47 ↓ | 0.45 ↓ | 1.00 ↑ | 0.80 ↑ | 0.70 ↑ | 0.94 ↑ | 0.50 · | 0.52 · | 0.50 · |
| white_snr10 | 0.32 ↓ | 0.41 ↓ | 0.37 ↓ | 1.00 ↑ | 0.96 ↑ | 0.91 ↑ | 1.00 ↑ | 0.50 · | 0.52 ↑ | 0.50 · |
| white_snr0 | 0.17 ↓ | 0.14 ↓ | 0.14 ↓ | 1.00 ↑ | 1.00 ↑ | 1.00 ↑ | 1.00 ↑ | 0.50 · | 0.59 ↑ | 0.50 · |
| pink_snr20 | 0.46 ↓ | 0.48 ↓ | 0.45 ↓ | 1.00 ↑ | 0.68 ↑ | 0.56 ↑ | 0.84 ↑ | 0.50 · | 0.51 · | 0.50 · |
| hum60_snr20 | 0.47 ↓ | 0.41 ↓ | 0.46 ↓ | 0.50 · | 0.49 · | 0.47 · | 0.47 · | 0.50 · | 0.51 · | 0.50 · |
| distort | 0.47 ↓ | 0.45 ↓ | 0.39 ↓ | 0.59 ↑ | 0.55 ↑ | 0.50 · | 0.58 ↑ | 0.50 · | 0.52 · | 0.50 · |
| lp8k | 0.48 ↓ | 0.48 ↓ | 0.51 · | 0.00 ↓ | 0.00 ↓ | 0.11 ↓ | 0.00 ↓ | 0.50 · | 0.50 · | 0.50 · |
| lp4k | 0.43 ↓ | 0.46 ↓ | 0.52 · | 0.00 ↓ | 0.00 ↓ | 0.00 ↓ | 0.00 ↓ | 0.50 · | 0.51 · | 0.50 · |
| trunc_sil3 | 0.44 ↓ | 1.00 ↑ | 1.00 ↑ | 0.49 · | 0.50 · | 0.51 · | 0.56 · | 1.00 ↑ | 0.00 ↓ | 0.50 · |
| trunc_cut5 | 0.40 ↓ | 1.00 ↑ | 1.00 ↑ | 0.49 · | 0.49 · | 0.49 · | 0.55 · | 1.00 ↑ | 0.00 ↓ | 0.50 · |
| noise_tail2_m40 | 0.89 ↑ | 0.98 ↑ | 0.99 ↑ | 1.00 ↑ | 0.57 ↑ | 0.59 ↑ | 0.89 ↑ | 0.50 · | 0.00 ↓ | 0.50 · |
| loop1s | 1.00 ↑ | 0.11 ↓ | 0.26 · | 0.44 ↓ | 0.46 · | 0.44 · | 0.56 · | 0.50 · | 0.69 · | 0.50 · |
| reverse | 0.50 · | 0.49 · | 0.76 ↑ | 0.50 · | 0.49 · | 0.50 · | 0.49 · | 0.50 · | 0.58 · | 0.50 · |
| gain_m12 | 0.50 · | 0.50 · | 0.50 · | 0.50 · | 0.52 · | 0.50 · | 0.50 · | 0.50 · | 0.49 · | 0.50 · |
| gain_m6 | 0.51 · | 0.51 · | 0.50 · | 0.50 · | 0.52 · | 0.51 · | 0.50 · | 0.50 · | 0.50 · | 0.50 · |
| gain_p6 | 0.50 · | 0.49 · | 0.50 · | 0.50 · | 0.50 · | 0.50 · | 0.49 · | 0.50 · | 0.51 · | 0.78 ↑ |
| gain_p12 | 0.51 · | 0.51 · | 0.51 · | 0.50 · | 0.49 · | 0.50 · | 0.49 · | 0.50 · | 0.50 · | 1.00 ↑ |
| fade2 | 0.65 ↑ | 0.73 ↑ | 0.84 ↑ | 0.49 · | 0.49 · | 0.50 · | 0.50 · | 0.62 ↑ | 0.00 ↓ | 0.50 · |
| fade4 | 0.78 ↑ | 0.82 ↑ | 0.84 ↑ | 0.49 · | 0.48 · | 0.50 · | 0.50 · | 0.97 ↑ | 0.00 ↓ | 0.50 · |

Clean-clip reference values (mean ± SD, min–max over 16 clips):

| metric | mean | SD | min | max |
|---|---|---|---|---|
| old_rm_sameclips | 0.1487 | 0.315 | -0.8331 | 0.6191 |
| ab_PQ | 7.723 | 0.47 | 6.901 | 8.557 |
| ab_CE | 7.22 | 0.776 | 5.826 | 8.245 |
| ab_CU | 7.701 | 0.565 | 6.306 | 8.298 |
| ab_PC | 5.766 | 0.684 | 4.119 | 6.739 |
| clap_laion_unfused | 0.4519 | 0.166 | 0.02221 | 0.6947 |
| muq_mulan | 0.1785 | 0.162 | -0.04059 | 0.59 |
| g_repetition | 0.2806 | 0.137 | 0.09604 | 0.5234 |
| g_noise_snr_db | 6.928 | 5.14 | 1.945 | 18.3 |
| g_cut_drop_db | 5.638 | 2.35 | 2.758 | 9.732 |
| g_bandwidth_hz | 1.611e+04 | 2.11e+03 | 9961 | 1.891e+04 |
| sig_flatness_all | 0.01003 | 0.0166 | 4.762e-05 | 0.05327 |
| sig_hf_ratio_all | 0.01634 | 0.0304 | 1.347e-05 | 0.1173 |
| sig_uhf_ratio_all | 0.0004778 | 0.00154 | 4.158e-09 | 0.00619 |
| sig_trailing_silence_s | 0 | 0 | 0 | 0 |
| sig_last1_rel_db_10s | -0.9315 | 2.27 | -6.687 | 2.468 |
| sig_clipping_ratio | 0 | 0 | 0 | 0 |

### Table 5. Natural fade vs bad endings (per clip mean over {fade2, fade4} × {trunc_sil3, noise_tail2_m40}, bootstrap over clips)

| metric | mean (fade − bad) | 95 % CI | d_sdclean | verdict |
|---|---|---|---|---|
| old RM smoke (52 AIME crops; pooled pairs) | n/a | d CI [+0.25, +0.37] | +0.31 | SEPARATES (fade higher) |
| old_rm_sameclips | +0.5058 | [+0.434, +0.5643] | +1.61 | SEPARATES (fade higher) |
| ab_PQ | +0.0765 | [-0.0008896, +0.1619] | +0.16 | NOT_SEPARATED |
| ab_CE | +0.1151 | [+0.003586, +0.2151] | +0.15 | SEPARATES (fade higher) |
| ab_CU | -0.02282 | [-0.08709, +0.037] | -0.04 | NOT_SEPARATED |
| ab_PC | +0.2259 | [+0.1482, +0.2964] | +0.33 | SEPARATES (fade higher) |
| clap_laion_unfused | +0.04286 | [+0.02264, +0.06334] | +0.26 | SEPARATES (fade higher) |
| muq_mulan | -0.007204 | [-0.0269, +0.01333] | -0.04 | NOT_SEPARATED |
| g_repetition | +0.01257 | [-0.01165, +0.03931] | +0.09 | NOT_SEPARATED |
| g_noise_snr_db | -50.29 | [-52.31, -48] | -9.78 | REVERSED (bad ending higher) |
| g_cut_drop_db | -39.73 | [-41.4, -37.69] | -16.94 | REVERSED (bad ending higher) |
| g_bandwidth_hz | -3959 | [-4510, -3495] | -1.88 | REVERSED (bad ending higher) |
| sig_flatness_all | -0.002914 | [-0.005889, -0.0006169] | -0.18 | REVERSED (bad ending higher) |
| sig_hf_ratio_all | -0.0007538 | [-0.001257, -0.000323] | -0.02 | REVERSED (bad ending higher) |
| sig_uhf_ratio_all | -0.0003016 | [-0.0003647, -0.0002474] | -0.20 | REVERSED (bad ending higher) |
| sig_trailing_silence_s | -1.464 | [-1.475, -1.448] | n/a | REVERSED (bad ending higher) |
| sig_last1_rel_db_10s | +104 | [+101.9, +105.7] | +45.83 | SEPARATES (fade higher) |
| sig_clipping_ratio | +0 | [+0, +0] | n/a | NOT_SEPARATED |

<!-- AUTO TABLES END -->
