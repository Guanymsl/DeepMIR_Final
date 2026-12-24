# 對 17:35 進度報告外部審查的回覆(2026-12-14 18:18)

**結果:7 點都已處理或排程；沒有改任何事先登記的驗收門檻。**
- 新增的 GPU 工作都排在原本空著的 RTX 5070 Ti 上：已部署 3 個 job(+665 分鐘);第 4 個(量測 job,+110 分鐘)也已通過獨立審查並部署。
- 這些 GPU 依據的是使用者 17:50 的「然後實驗室gpu還是空的 用好用滿」。這和審查文中的「目前不追加其他GPU預算」不同。若要撤回，最早要開跑的 seed-46 job 約在 20:40 以後才會開始，在那之前撤回不會浪費任何運算。

**更新(18:35):**
- 量測 job 的獨立審查結論是 ADOPT,六項全 PASS。
- 它指出分析計畫有兩個 MAJOR,都已在資料出來前修正，見 \`MEASUREMENT_PREREG.md\` §7:
  - DDPO / A1 沒有訓練紀錄的偏離，所以 C3 的 n 是 60;
  - 「CI 含 1」只讀成「不確定」,而且 on-policy 統計量與固定狀態偏離是兩個不同的量。
- phase 11 已於 18:34 部署，fairness 上限 3165。

## 逐點回覆
### 1. 舊 A3/A6 對照組的公平性(train.py 版本、resume、optimizer、RNG、scheduler)
- **獨立公平性稽核(獨立 Claude agent,唯讀)的結論是「大致公平，有但書」(FAIR WITH CAVEATS)。**
- **續跑方式:** 四個重用對照都從頭訓練 160 次更新，在第 160 次 fork 一次，再接著跑完第 161–640 次。不是審查文推測的 1280 → 2560 續跑。
- **fork 還原的狀態:**
  - 還原 LoRA、old policy、AdamW(step 從 160 接續到 640)與 python / numpy / torch / CUDA 四個隨機數狀態;
  - 沒有學習率排程;
  - prompt 順序與 rollout、timestep、noise 的種子都只由 seed 與絕對更新次數決定。
- **程式版本(審查的「高」嚴重度項):**
  - 版本確實不同:只有 A6 s46 全程用 89da052;其他三個對照的前 160 次更新用較早的版本。
  - 差異只在流程、milestone、guard 與 log 欄位;credit / objective / generator 在每一段都逐位元相同。
  - 在 RTX 5090 上，三個 train.py 版本的 40 次更新軌跡逐位元相同。
  - **稽核判定:LOW。**
- **硬體:** RTX 5070 Ti 不能逐位元重現(從第 2 次更新就分岔)。這是額外變異，不是偏差。
- **已改正:** v1 launcher 說明文字誇大了「哪個快照訓練了對照組」。v2 已改正，只改 docstring,程式未變。
- **新增的免費檢查(已預先登記，見 T3_PREREG §11):**
  - c 停在下限時,PDA6 與 A6 完全相同。
  - 因此 seed 42 的 PDA6 log 在 c 首次上升前的每一列，必須和 A6 對照逐位元相同(最大差 = 0)。
  - 相同 → 新格與重用對照的實作、續跑方式等價;不同 → 報告標為「實作不等價」。

### 2. 固定共同狀態的 reference deviation 面板
- **量測 bundle `measurement_v1` 已通過獨立審查並部署(phase 11)。** 預先登記在 `rm_robustness/MEASUREMENT_PREREG.md`。
- **共同狀態:**
  - reference_gradient 開發 pool 的 8 個 prompt × 2 個 **A0**(未訓練模型)rollout × 8 個固定 timestep = 128 個狀態;
  - noise 由 CPU 隨機數產生器決定。
- **每個 checkpoint 的 D_fixed:** `nft_loss` 同一個遮罩平均的 (v_θ − v_ref)²。另存未遮罩、各 timestep、各秒版本。
- **量測對象:**
  - 20 個 seed 的 A3 / A6 2560 對照、17 個 A6_perm;
  - LR 篩選、DDPO、A1;
  - 4 個 milestone;
  - R0A6 s46。
- **檢驗:** 「A6 的偏離約是 A3 的 10 倍」這個說法，在固定狀態下是否仍成立。
- **重用:** 狀態存檔(只留在叢集內),之後的 T3 / R0 格會在完全相同的狀態上量。

### 3. factorial s46 是否有完整四格
- **確認只有三格(A3、A6、R0A6),沒有 R0A3。** 因此不會把它當成交互作用的第二個 seed。
- **已補 R0A3 s46:** `fact_r0_a3_lane1_s46`,phase 10 已部署。分析規則見 FACTORIAL_PREREG §7.9 與 §7.10:
  - 新 job 重新生成的列用不同的 set 標籤;
  - 交互作用同時報告跨 job 與同 job 兩種算法，正負號不同時記為「不確定」;
  - seed 46 的交互作用只是描述性結果，不進 10:00 驗收。

### 4. 真正 A0 的共同 benchmark
- **A0 = A3 對照的 adapter,把所有 LoRA B 設為 0**(ΔW = BA = 0,與 base 模型功能相同;測試逐層確認)。
- **面板:** 用既有、已審查的評估器跑 seed 46 與 42 兩個配對面板(A3、A6、A0;24 個開發 prompt)。
  - 報告各臂絕對分數、A3 − A0、A6 − A0、A6 − A3,附 95% CI。
  - 附帶兩個描述性量測：同卡評估雜訊，以及 5090 ↔ 5070 Ti 的卡型效應。
- **排程:** 量測 job 在 lane 1 的優先序是 13,排在 seed-46 T3(14 / 16)與 R0A3(17)之前，預計約 20:40 – 22:30 執行。

### 5. PDA6 的宣稱範圍
- **dual_reference_v2 是既有自適應約束最佳化思想的應用**(PPO / RLHF 的自適應 KL 控制器、constrained MDP 的 Lagrangian / primal-dual 方法)。
- 我們**不宣稱**嚴格滿足約束，也不宣稱收斂保證;只報告實際的偏離軌跡與 c 軌跡。
- 已寫進 T3_PREREG §10;正式 PDF 會沿用這個措辭。

### 6. MGDA 與 soft-min 的負面結果
- 全部保留在 `rm_robustness/mo_offline/R1_RESULTS.md` 與 `R2_PREREG.md` / `r2_softmin_logs.json`:
  - MGDA 在 A3@2560 不可估;
  - 在 A6@2560,區塊梯度共線，解退化;
  - 時間區塊多目標重加權暫時降級。
- **沒有為 MGDA / soft-min 追加任何 GPU。** 今天新增的 GPU 都用在第 2 – 4 點與 T3 的第二個 seed。

### 7. 事先登記的驗收條件
- **門檻一個都沒改。** 今天 prereg 的修改全都寫在對應資料存在之前，而且只是分析細節的補齊:
  - 合併 bootstrap 改為 prompt 聯合重抽;
  - 不一致規則適用範圍;
  - 比較用同 job 的 A3;
  - 對稱但書;
  - 標籤唯一;
  - 同 job 交互作用。
- 每一處都附時間戳與「在資料存在之前」的聲明。

## GPU 與時程(預估)
| lane | 內容 | 預估 |
|---|---|---|
| 5090 | long pair s43(進行中)→ long pair s44 → factorial s42 → T3 s42 | 到明天約 11:10 |
| 5070 Ti lane 1 | R0A6 s46(進行中，約 19:55 完成含面板)→ D1b A3 → **量測 job** → T3 PDA6 s46 → T3 DMA6 s46 → R0A3 s46 | 到明天約 09:40 |
| 5070 Ti lane 2 | D1b A6(等記憶體:同節點有非本專案的 CPU 評估 job 佔用)| 不確定 |

- **fairness 上限:** 2390 → 3055(phase 10)→ 3165(phase 11,量測 job)。兩者都已部署。
- **診斷上限:** 195,不變。
- **PDF 交付:** factorial、T3、D1b 與 baseline reconciliation 都完成後，依指示交付正式研究審查 PDF 與匿名化 ZIP。
