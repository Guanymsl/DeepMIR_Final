# 下一階段研究計畫(2026-12-22 16:10 TW)

## 0. 順序(使用者指示)
1. **第一優先：已規劃的核心實驗。** 這包括 Wave 27、Wave 28,以及它們的正式評估和統計。
2. **現在就平行開始，不佔 GPU:**
   - CPU 分析(§2);
   - 數學推導與數值驗證(§3);
   - 新實驗的設計、預註冊、程式和審查(§4)。
3. **新的 Reward Hacking GPU 實驗:** 核心實驗全部完成後才開始。只挑少量；先跑單 seed pilot,通過事先定義的 gate 才做多 seed 複驗。不重跑已完成的實驗，不做大規模 sweep。

## 1. 核心實驗 GPU 時程(依實測時間推算;wave 28 builder 會在 ESTIMATE_28.md 給定版)

**實測來源:** 叢集各 run 的 `STATUS.json` 中的 elapsed。
- 1.5 原版 NFT(1×4,200 次更新,5090):36.7–38.0 分鐘。
- DDPO(1×4,200 次更新):39.7–41.5 分鐘。
- P3E 配方 u200:前 50 次 ≈ 40,S4 33–35,S5 67–69,合計 ≈ 142 分鐘;峰值 15.4 GB VRAM。
- v1 原版 NFT:42–43.5 分鐘。v1 用 P3E 配方的時間是外推值，約 166 分鐘(150–185)。

| 項目 | 卡 | GPU 時數(點估計) |
|---|---|---|
| 主線剩餘：V1D ×3、P3E S5 ×6、P3E TEST ×12、V1E | 5090 | ≈ 16 h |
| Wave 28 核心:SFT 原版 NFT / R0 / R1 / DDPO ×3 seeds、smoke、Base 補評估 | 5090 | ≈ 18.7 h |
| F1 / F2:Base 與 SFT 的 Mean(原版 NFT 配方)×3 | 5090 | ≈ 4.3 h |
| F3 / F4:v1 R0 / R1(P3E 配方)×3 | 5090 | ≈ 16.6 h(外推) |
| SFT R2 ×3(最低優先) | 5090 | ≈ 7.1 h |
| SFT_CAL、全部 SFT / v1 的 test100、同卡檢查、試聽音檔 | ws3 | ≈ 5 h(分散在各訓練之後) |

**為什麼訓練全部放在 5090:**
- P3E 配方的峰值 15.4 GB,超過 5070 Ti(16.3 GB)保留 15 % 餘裕後的上限。
- Base 的對照組都是在 5090 上訓練的。

**完成時間(台灣時間，點估計，不含 csi-umi-q4 的執行時間):**

| 里程碑 | 時間 |
|---|---|
| 三項主線 | 12/23 約 08:00 |
| SFT 核心 | 12/24 約 03:00 |
| F1 / F2 | 12/24 約 07:00 |
| F3 / F4 | 12/24 約 23:40 |
| SFT R2 與最後的評估 | 12/25 約 07:30 |

**不確定性:**
- 使用者自己的 csi-umi-q4 正在 5090 上跑，結束時間未知。它跑多久，整條 5090 時程就往後延多久。
- 訓練時間的實測波動約 ±3 %。v1 P3E 配方是外推值，可能 ±10 %。

**時間不夠時的砍法:**
- 先砍 SFT R2,提早約 7 小時;
- 再整組砍 F3 / F4,再提早約 17 小時。
- 核心各組的 seed 和正式 test100 不砍。

## 2. CPU 分析計畫(實驗室遠端)
**資源上限:**
- 每個工作最多 4–8 核(`OMP_NUM_THREADS`、`taskset`),`nice 19`。
- 記憶體用 `ulimit -v` 加我們自己的 RSS watchdog 限制(Slurm 不強制 `--mem`)。
- 只用已授權的節點，不碰其他使用者，不影響 GPU job 的資料載入。

| # | 工作 | 輸入 | 產出 | CPU 時間估計 |
|---|---|---|---|---|
| C1 | 盤點所有 run:id、generator、配方、seed、卡、checkpoint、音檔目錄、log | 叢集 `ext/`、`runs/` | `RUN_MANIFEST.csv` | 約 1 h |
| C2 | 對現有音檔做頻譜分析：頻譜重心、rolloff、頻帶能量比、BS.1770 響度、crest factor、時間包絡、淡出。每組對自己的 Base 比較 | test100 / D100 / P3EL / V1C 音檔 | 表格與圖 | 約 4–6 h |
| C3 | 反事實濾波：對現有音檔做 LPF、HPF(多個截止頻率)、增益、淡出修改，再用 M3 評分(先量 CPU 速度;Audiobox 若太慢就只抽小樣本) | 同上 | RM robustness 表 | 約 6–10 h |
| C4 | 重建訓練曲線：reward、grad norm、reference MSE / KL、drift;有記錄的驗證集 CLAP / FAD | `training_log.csv`、驗證紀錄 | 曲線與表 | 約 2 h |
| C5 | 統計:ΔM3、ΔFAD、ΔCLAP、Δ頻譜重心的相關;配方 × generator × reward 的交互作用;bootstrap。一律用完整篩選，不手挑組別 | C2–C4 | 檢定報告 | 約 3 h |

## 3. 數學研究清單(每項都標明是定理、假設、近似、模擬，或實際模型證據)

| # | 題目 | 數值驗證方法 |
|---|---|---|
| M1 | DDPO 與 DiffusionNFT 的更新方向和有效步長(Adam 正規化、ρ ≡ 1、單一 inner epoch) | 玩具高斯擴散 + autograd 與有限差分 |
| M2 | Reward hacking 的形成：r = r* + b(x);當 ∇b 和「變暗」方向相關時會漂移 | 線性高斯模型的閉式解 + Monte Carlo |
| M3 | Reward 梯度與 reference 梯度的交互作用：駐點 ∇R = c∇D,c_ref 的劑量反應 | 和已量到的 c_ref 劑量資料對照 |
| M4 | Gradient SNR(對 G、每次更新的 prompt 數)、NFT reference MSE 與 KL 的關係、drift | 模擬 + 實際 log |
| M5 | Mean / Min ensemble 的性質與失效條件(兩個 RM 誤差的相關 ρ、飽和、min 的切換不平滑) | Monte Carlo |
| M6 | Generator 初始分布 × RM 偏差:p* ∝ p0·exp(r/β);偏差效應和 p0 在偏差區的質量有關(v1 為什麼比較耐受) | 模擬 + 三種 generator 的實測 |
| M7 | 候選方法：限制式最佳化(頻譜或 FAD 代理的 Lagrangian)、robust reward(mean − k·std、最差情況)、資料正則(真實音訊的 flow-matching loss) | 玩具模型推導與模擬 |

## 4. 新實驗候選(核心實驗完成後才上 GPU;先單 seed pilot,有 gate)

| # | 候選 | 對應數學 | 重用 |
|---|---|---|---|
| E1 | 頻譜限制式 NFT(重心 / rolloff 偏離 Base 時加懲罰，或用 Lagrangian) | M2、M7 | 1.5 Base / SFT 的設定 |
| E2 | 不確定性懲罰的 ensemble:mean − k·std | M5、M7 | P3E 程式 |
| E3 | 資料正則 NFT:加入 train 集真實音訊的 flow-matching loss | M7 | train 音訊 |
| E4 | RM 端修正：用 LPF 負例重訓 M3 的 MLP 頭(可能 CPU 就能訓練) | M2、C3 | M3 的凍結編碼器 |
| E5 | 用獨立指標挑 checkpoint 或早停(不訓練，只評估已有 checkpoint) | M3、C4 | 已有 checkpoint |

- **怎麼挑:** 依 C2–C5 和 M1–M7 的結果選 2–3 項，先做文獻與新穎性檢查，再寫預註冊、程式、CPU 與 synthetic 測試、GPU-hours 估算，最後經獨立審查。
- **預計完成時間:** C1–C5 約 1–1.5 天;M1–M7 約 1–2 天;候選實驗的設計到審查在 12/25 核心 GPU 實驗結束前完成。

## 5. 限制
- **哪些不需要筆電:** 實驗室的 controller(cron)會自己推進所有已部署的項目。
- **哪些需要筆電:** 建置、審查、部署 wave 28,以及撰寫並啟動 CPU 分析，都要筆電開著、本機的 Claude 在執行，因為 SSH 是經由筆電的 WSL。
- **筆電關機的影響:**
  - 已部署的實驗照常進行;
  - Wave 28 和 CPU 工作暫停，等筆電開機再接續;
  - 5090 前面還有約 16 h 的主線加 csi-umi-q4 要跑，所以只要在約 12–14 小時內恢復,wave 28 在 5090 上不會延後。
