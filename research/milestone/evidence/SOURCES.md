# evidence/ 來源對照

本資料夾的檔案都由 milestone 匯出流程產生：叢集上以純 Python 讀取既有評估結果(只讀)、在叢集上完成匿名化，只把匿名化後的 CSV 傳回;統計在本機重算。所有路徑都寫成相對路徑:`cluster:` 開頭的是叢集使用者家目錄下的相對路徑，其他是本機研究資料夾下的相對路徑。

## 1. 檔案
| 檔案 | 內容 | 來源 |
|---|---|---|
| `per_clip_anonymised.csv` | 552 列 = 23 個(家族, 臂)× 24 個 prompt。欄位見 §2 | 叢集 `cluster:claude_eval/results/perclip/<set>.perclip.json`(Audiobox、MuQ、CLAP-m、signal 指標、CLAP-s)與 `cluster:tnft_r2_microbatch_v1_20261213/outputs/<set>/<arm>/*.json`(逐秒 RM `r`) |
| `benchmark_main.csv` | 長格式主表:family, panel, arm, metric, value, n, source | per-clip 平均(本機由上一檔計算)、叢集 `cluster:claude_eval/results/<set>.json`(多樣性、FD)、`rm_robustness_2026-12-14/results/fixdev_analysis.json` 與 `temporal_profile.json`(G、T5)、run 的 `summary.json` 與 controller ledger(成本) |
| `contrasts.csv` | 配對對比:family, contrast, metric, mean, ci_lo, ci_hi, n, method, preregistered,另加 p_signflip_20000、p_holm、holm_family | 本機由 `per_clip_anonymised.csv` 重算(bootstrap B = 10000、sign-flip 20000、Holm);多樣性對比來自叢集 `<set>.json` 的 within-job 差與 permutation p |
| `SOURCES.md` | 本檔 | — |

## 2. `per_clip_anonymised.csv` 欄位
| 欄位 | 定義 | 原始欄位 |
|---|---|---|
| family | s46 / s42 / s43 / s44(訓練 seed 家族) | 由 set 名稱對應 |
| arm | 臂名稱(與 BENCHMARK.md §2 相同) | 由 set 與面板資料夾對應 |
| prompt_idx | sha256(salt + example_id) 的前 10 個 hex 字元;salt = 32 bytes 隨機值，只存在於叢集上的匯出程序記憶體中，沒有寫入任何檔案。同一家族內可用來配對，無法反查 prompt | example_id(未輸出) |
| PQ, CE, CU, PC | Audiobox Aesthetics 四軸 | perclip `audiobox` |
| MuQ_text_sim | MuQ-MuLan caption–audio cosine | perclip `muq` |
| CLAP_center10s_sidecar | `laion/clap-htsat-unfused`,[10, 20) s,生成當下的 float 波形 | perclip(sidecar 欄位) |
| CLAP_center10s_music | laion_clap music HTSAT-base,[10, 20) s,16-bit WAV | perclip `CLAP_center10s_music` |
| RM_mean, RM_body, RM_tail | 逐秒 RM r 的 30 秒 / 0–24 s / 24–30 s 平均 | sidecar `r`(30 個值);RM_mean 與 sidecar `R` 最大差 1.4e−7 |
| last1_rel_db | 最後 1 秒 RMS 位準 − 主體 [5, 25) s 位準(dB) | perclip signal |
| trailing_silence_s | 額外欄位：尾段連續 50 ms frame RMS < 1e−3 的秒數 | perclip signal |

**刻意不輸出:** example id、caption / prompt 文字、生成種子、檔案路徑、主機或使用者名稱。set 名稱中的工作站片段一律寫成 `*`。

## 3. (家族, 臂) → 叢集 set
| family | arm | set | 面板資料夾 |
|---|---|---|---|
| s46 | A0 | `meas_a0_fixdev_lane1_s46` | A0 |
| s46 | A3 | `meas_a0_fixdev_lane1_s46` | A3 |
| s46 | A6 | `meas_a0_fixdev_lane1_s46` | A6 |
| s46 | R0A3 | `fact_r0_a3_lane1_s46` | R0A3 |
| s46 | R0A6 | `fact_r0_a6_*_s46` | R0A6 |
| s46 | PDA6 | `dm_pd_lane1_s46` | PDA6 |
| s46 | DMA6 | `dm_lr_lane1_s46` | DMA6 |
| s42 | A0 | `meas_a0_fixdev_lane1_s42` | A0 |
| s42 | A3 | `meas_a0_fixdev_lane1_s42` | A3 |
| s42 | A6 | `meas_a0_fixdev_lane1_s42` | A6 |
| s42 | A3@5090 | `fair_a1_lr3e4_s42_2560` | A3 |
| s42 | A1_DDPO_lr3e-4_2560 | `fair_a1_lr3e4_s42_2560` | A6 |
| s42 | A1_DDPO_lr1e-4_1280 | `fair_ddpo_lr1e4_1280_s42_eval` | A6 |
| s42 | A1_DDPO_lr6e-4_1280 | `fair_ddpo_lr6e4_1280_s42_eval` | A6 |
| s42 | A3_1280 | `fair_ddpo_lr1e4_1280_s42_eval` | A3 |
| s42 | A3_lr4e-5_640 | `fair_lr_nft_high_s42_retry1` | A3 |
| s42 | A6_lr4e-5_640 | `fair_lr_nft_high_s42_retry1` | A6 |
| s42 | A3_lr2.5e-6_640 | `fair_lr_nft_low_s42` | A3 |
| s42 | A6_lr2.5e-6_640 | `fair_lr_nft_low_s42` | A6 |
| s43 | A3 | `fair_long_pair_5090_s43` | A3 |
| s43 | A6 | `fair_long_pair_5090_s43` | A6 |
| s44 | A3 | `fair_long_pair_5090_s44` | A3 |
| s44 | A6 | `fair_long_pair_5090_s44` | A6 |

- 同一 set 內的面板資料夾名稱(A3 / A6)是位置名稱，不一定是臂;上表已逐一核對 checkpoint。
- s42 的 A0 / A3 / A6 來自量測 job(RTX 5070 Ti);`A3@5090` 是同一 A3 checkpoint 在 RTX 5090 的再生成。`A3_1280` 是 A3 s42 run 第 320 次更新的 milestone。

## 4. 其他數值來源
| 數值 | 來源 |
|---|---|
| G、T5(各 checkpoint) | `rm_robustness_2026-12-14/results/fixdev_analysis.json`:D_fixed、D_fixed_by_second(T5 = 第 25–30 秒占比) |
| 固定狀態家族平均(A3 19 seeds、A6 20、A6_perm 17) | `rm_robustness_2026-12-14/results/temporal_profile.json`(families);G 平均由 fixdev_analysis.json 計算 |
| C2 比值、C6 = 0.782 | `fixdev_analysis.json`(C2、C6_per_second);MEASUREMENT_RESULTS.md |
| D_logged final-20 | `fixdev_analysis.json`;PDA6 / DMA6 取自 `rm_robustness_2026-12-14/update_scale/T3_S46_RESULTS.md` |
| updates / samples / wall-clock | 叢集 `cluster:tnft_r2_microbatch_v1_20261213/results/<run>/summary.json`(elapsed_seconds)與 manifest |
| ledger 分鐘 | 叢集 `cluster:tnft_r2_microbatch_v1_20261213/after10/state.json`(只讀;每 job 的預約 / 計費分鐘，不是實測) |
| 多樣性、FD | 叢集 `cluster:claude_eval/results/<set>.json`(`diversity`、`fd`;FD reference = MusicCaps 322 首，或同 job 的 A0 / A3) |
| 跨家族統合 A6 − A3 | `rm_robustness_2026-12-14/benchmark/a12_meta_out.json` |
| 預先登記 | `rm_robustness_2026-12-14/FACTORIAL_PREREG.md` §3–§5;`rm_robustness_2026-12-14/update_scale/T3_PREREG.md` |
| §5 舊評估 | `deepmir_local_research_wt/notes/temporal_nft_report_2026-12-11.md`(§6.2、§6.6–§6.10);`deepmir_local_research_wt/notes/temporal_nft_report_2026-12-12.md`(§1.6、§2.1–§2.4、§5.1–§5.2、附錄 B);`local_eval_2026-12-14/BENCHMARK_2560_RESULTS.md`;`fairness_panel_2026-12-14/DEV_PANEL_ATLAS.md` |
| 預算 / Pending 狀態 | `reports_2026-12-14/EVENING_REPORT_2026-12-15_v2_1500.tex`(預算表);ledger(ATTEMPT 狀態) |

## 5. 本機重算的方法
- 配對：同家族內以 prompt_idx 配對(每個 prompt 一個生成種子;叢集檢查四個家族都是 24 / 24)。
- CI:prompt bootstrap,B = 10000,95% 百分位;交互作用用逐 prompt 的 (R0A6 − R0A3) − (A6 − A3)。
- p:sign-flip randomisation 20000 次，雙尾;Holm 在每個家族 × 參照內，指標 PQ、CE、CU、MuQ_text_sim、CLAP_center10s_sidecar、RM_mean。
- 亂數種子由對比名稱的 sha256 決定，可重現;與既有報告的 Holm p 有 ±0.01 量級的亂數差。
