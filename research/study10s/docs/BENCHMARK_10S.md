# BENCHMARK_10S:10 秒正式專題(Track A)自動指標表(2026-12-15 23:46 更新)

**狀態:只有 A0(ACE-Step 1.5 base,未訓練)有實測值。A3(DiffusionNFT)、A1(DDPO)與正式 Best-of-N 需要組員的新版 RM,全部標 Pending。本表不得與 30 秒 Temporal 研究(Track B)的數字混用。**

- 設定:10 秒、48 kHz 立體聲、ACE-Step 1.5 SFT、50 步、shift 1.0、guidance 1.0、instrumental = true、lyrics = "[Instrumental]"。生成卡為 RTX 5070 Ti(controller job 1500 與補題 job 1502,都 PASS;重現誤差最大 3.05e−5,容許 1e−3)。
- 評估：本機 RTX 4050,`eval10.py`(Audiobox Aesthetics、CLAP、MuQ-MuLan、VGGish / PaSST、訊號統計)與 `clap_hw3_10s.py`(HW3 CLAP 協定)。
- **純器樂規則**(INSTRUMENTAL_COMPLIANCE.md):原 dev 面板 20 題中有 10 題要求人聲，已排除，並依固定規則補上 10 題(job 1502,PASS)。下表 (b) 是 20 題器樂面板;(a) 是舊面板，只作紀錄。
- 小 n 的 FD 不是 FAD;KL-PaSST 只對壓縮檔中有 MusicCaps 參考音訊的 prompt 計算。

## (a) 舊面板 v1(20 題，含 10 題要求人聲;已被取代，僅作紀錄)
| 指標 | 平均(sd) |
|---|---|
| Audiobox PQ / CE / CU / PC | 7.735 (.578) / 6.520 (.622) / 7.698 (.515) / 4.523 (1.454) |
| CLAP unfused(文字對齊) | .433 (.125) |
| CLAP HW3 music checkpoint | .244 (.098) |
| MuQ-MuLan | .198 (.149) |
| KL-PaSST softmax / sigmoid | 2.038 / 5.035 |
| 舊 RM(參考，不是訓練用 RM) | −0.889 (.361) |
| FD-VGGish(20 首，不是 FAD) | 12.92 |
| 跨 prompt 多樣性 CLAP / MuQ / VGGish | .411 / .477 / .246 |
| 推論時間(每首) | 1.497 s |
| 最後有聲時間 / 尾端靜音 / last1_rel_db | 6.975 s / 0.86 s / −39.2 dB |

## (b) 器樂面板(20 題,k = 0)
| 指標 | 平均(sd),n = 20 |
|---|---|
| Audiobox PQ / CE / CU / PC | 7.510 (.843) / 6.378 (.811) / 7.597 (.673) / 4.436 (1.454) |
| CLAP unfused | .434 (.123) |
| CLAP HW3 music checkpoint | .261 (.108) |
| MuQ-MuLan | .178 (.146) |
| KL-PaSST softmax / sigmoid | 1.448 (1.251) / 5.157 (3.577) |
| 舊 RM(參考，不是訓練用 RM) | −0.780 (.460) |
| 推論時間(每首，RTX 5070 Ti) | 1.512 s |
| 最後有聲時間 / 尾端靜音 / last1_rel_db | 7.050 s / 0.96 s / −40.0 dB |
| 人聲自動檢查(PaSST / CLAP) | k = 0:0 / 20、2 / 20 標記;全部 320 首:0、14(4.4%,與偵測器在器樂參考音訊上約 5% 的誤報率相當) |
| FD-VGGish、跨 prompt 多樣性(20 題) | Pending(兩批分開評估，合併的 set-level 指標尚未重算) |
| MQAScore、新版 RM | Pending |

- 10 題時的數值(PQ 7.455 等)保留在 INSTRUMENTAL_COMPLIANCE.md 的紀錄中;正式 Baseline 以本表 20 題為準。

## (c) 正式比較(全部 Pending)
| 臂 | 說明 | 狀態 |
|---|---|---|
| A0 | ACE-Step base | 器樂面板 20 題完成(表 b) |
| A3 | Standard DiffusionNFT,新版 RM,lr 由預先寫好的篩選規則決定 | Pending:需要新版 RM |
| A1 | DDPO,新版 RM,lr 由篩選規則決定 | Pending:需要新版 RM |
| BoN-N(N = 1, 2, 4, 8, 16) | 從共用候選池以新版 RM 選擇;N = 1 = A0 k = 0 | Pending:需要新版 RM(候選池 20 題 × 16 首已生成) |

## (d) Best-of-N 候選池的探索性分析(舊 RM 當選擇器，不是正式結果)
在 20 題器樂 prompt × 16 首上(math/bon/REAL_POOL_OLDRM_EXPLORATORY.md §6):
- 舊 RM 的 Best-of-16 讓 Audiobox PQ +0.48 [+0.27, +0.70]、CE +0.88 [+0.50, +1.20]、CU +0.45、PC +0.75;
- CLAP-m −0.008 [−0.036, +0.020]、MuQ +0.019 [−0.039, +0.076],都不顯著;
- 10 題時「結尾較安靜」的觀察在 20 題時沒有重現(+1.0 dB,n.s.),已撤回。
- 舊 RM 的 R16 = 1.47 [1.34, 1.62],低於預先登記的預測帶(P2 帶內條件不成立;上尾較輕)。
- 正式 Best-of-N 只用新版 RM 選擇，不提前用任何代理指標挑選。

## 教師指標
HW3 投影片第 4 頁的必做清單是 FAD、CLAP、KL(MQAScore 為選做);第 6 頁列 av-benchmark 的 FD-VGG、KL-passt 與 CLAP(music_audioset_epoch_15_esc_90.14.pt)。最可能的三項是 FD-VGGish、KL-PaSST、CLAP(HW3 協定)。**仍未經使用者或課程方確認。**三項都已實作並計算。
