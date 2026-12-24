# Expr4 延伸研究：唯讀盤點（2026-12-17 14:45Z，台灣 22:45）

**結果：** Controller 正常自主運作，與 Claude 是否在線無關，目前沒有任何 FAIL 或 REVIEW。
- 61 個 plan item 中已完成 13、執行中 1、Slurm 排隊 3。
- 5090 上還有 11 項可接著跑，約需 9.3 GPU-h，預估 12/18 約 00:00Z（台灣 08:00）跑完。
- **另有 31 項卡在 ws2（RTX 5070 Ti，Not responding）：** 27 個訓練變體、X01b、R01/R02，加上最終收尾 X99c。這是目前唯一會讓大量任務停滯的條件。

本次只讀取，沒有修改 Controller、取消、重新提交或新增任何實驗。資料來源：
- `state.json`、`plan.json`（皆為 24e 版）、`squeue`、`scontrol show job`、`sinfo`；
- 各 job log 時間戳、`ext/*/STATUS.json`、experiment YAML、PREREG 與 MATH 文件。

本機時間已核對：Slurm 顯示的是 UTC。

---

## 1. 任務計數

61 個 plan item 的組成：57 項研究任務，加上 4 個預先審查過的重試槽（R01–R04 各有一個 `_r2`）。

| 狀態 | 數量 | 項目 |
|---|---:|---|
| 已完成 PASS | 13 | XS_smoke、XS_smoke_train、X00–X07（8 項）、X99a、R03、R04 |
| 執行中 | 1 | X08_gradbank（job 1631，ws） |
| Slurm 排隊中 | 3 | T04（1632，ws，X08 結束即開跑）；R01/R02（1615/1616，ws2 down*，實際受阻） |
| Controller 待提交（5090，可執行） | 11 | T02、T12、T09、T10、T19、T20、T23、T24、T29、T30、X99b。相依都已通過，只等 lane 0 的佇列名額（每 lane 最多 2 個） |
| 受阻：等 ws2 恢復 | 28 | T01、T03、T05–T08、T11、T13–T18、T21、T22、T25–T28、T33–T40（共 27 個 T），加上 X01b。相依已通過，但 lane 1 的 2 個名額被卡住的 R01/R02 佔用 |
| 受阻：等相依結束 | 1 | X99c 最終收尾：after_ended 48 項，目前等 T03 |
| 待命重試 | 2 | R01_r2、R02_r2：只在原作業結束仍未 PASS 時才會提交 |
| 不需要 | 2 | R03_r2、R04_r2：原作業已 PASS |
| FAIL / REVIEW / MISSING | 0 | — |

R01/R02 另外列入「受阻」計算時，實際受 ws2 影響的研究任務共 **31 項**：27 個 T、X01b、R01、R02、X99c。

## 2. GPU 與作業（14:43Z）

| GPU | Node | Job ID | 實際任務 | 狀態 | 進度 | VRAM | RAM |
|---|---|---|---|---|---|---|---|
| RTX 5090 | ws | 1631 | X08 固定狀態梯度庫 | RUNNING 33 分 | 第 2/4 狀態（ddpo_u200）13/32 prompts | 未即時量測（結束時寫入 STATUS） | 申請 64 GB |
| RTX 5090 | ws | 1632 | T04（NFT seed 44） | PENDING，排在 X08 後 | 0/200 輪 | — | 申請 40 GB |
| RTX 5070 Ti | ws2 | 1615、1616 | R01/R02 5070 Ti 複製實驗 | PENDING；節點 down* Not responding | 0/200 | — | 申請 40 GB |
| RTX 5070 Ti | ws2 | 1608、1612（他人 `temp`） | 他人作業，TimeLimit UNLIMITED | PENDING（1612 依賴 1608） | — | — | 申請 40 GB |
| — | ws3 | — | 不使用（down*） | — | — | — | — |

- **GPU 閒置原因：** ws2 與 ws3 都是 down*（Not responding），要等管理員處理；5090 沒有閒置。
- **最新 SHA：** GitHub `claude/local-research-20261213` 在 e3a0990，與本機一致。
- **Controller 狀態：** cron tick 14:27:01Z；active 4；stopped False；ENABLED 存在；HOLD 與 DONE 都不存在。

## 3. X08 還要多久？T04 是什麼？

**X08_gradbank**（14:10:03Z 開始；TimeLimit 3 h 15 m，上限 17:25Z）
- **內容：** 4 個固定狀態（DDPO θ0、DDPO u200、NFT θ0、NFT u200），每個狀態 32 prompts × 16 樣本。
- **每個狀態存兩份：** 每個樣本的 LoRA 梯度分量（精確 Gram 矩陣）和 CountSketch。
- **用途：**
  - Study 1：梯度 SNR 對 G 的關係；
  - Study 2：各 advantage 估計量的 SNR；
  - 「DDPO 為何幾乎不動」：DDPO 與 NFT 的 SNR 比較。
- **實測進度：**
  - 第 1 個狀態 ddpo_theta0：14:10 → 14:34，每個 prompt 約 41 s，線性檢查 rel err 0.014（PASS）。
  - 第 2 個狀態 ddpo_u200：14:43 時 13/32，預計 14:58 完成。
  - 剩下兩個 NFT 狀態，每個樣本 3 個梯度分量（DDPO 是 2 個），預估每個狀態 24–29 分。
- **預估：** 約 **15:50–16:10Z（台灣 23:50–00:10）** 結束，也就是從 14:45 起還要約 1.1–1.4 小時，離 TimeLimit 還有 1 小時以上的餘裕。

**T04**
- **設定：** Standard DiffusionNFT，seed 44，其餘全照正式設定：
  - lr 1e-4、reference coefficient 1e-4、G = 4、200 輪、CFG 1、50 步、10 秒器樂。
- **問題：** 不同 seed 下，NFT 的 M3 reward hacking 與頻譜塌縮是否會重現。和 T03（seed 43）、正式 s42 一起構成 NFT 的 3 個 seed。
- **跑法：** 訓練完在同一節點立刻做 EVD（D100 開發集評估）。
- **時間：** 5090 預估約 38 分，TimeLimit 77 分。若 X08 在 16:00Z 結束，T04 約 16:00 → 16:40Z。

## 4. Controller 接下來的提交順序

規則：
- 每條 lane 依 priority 由小到大，最多 2 個作業在 Slurm（1 個跑、1 個排），全域 active 上限 4。
- Slurm 端的優先權全部相同，等於 FIFO 加 backfill。

**Lane 0（RTX 5090）：** X08（執行中）→ T04（已排）→ T02 → T12 → T09 → T10 → T19 → T20 → T23 → T24 → T29 → T30 → X99b（中途彙整）。X99c 最後才跑，但要等 lane 1 全部結束。

**Lane 1（RTX 5070 Ti，ws2 恢復後）：**
1. R01 → R02（已排）。
2. **他人作業：** temp 的 1608、1612 都綁定 ws2、TimeLimit UNLIMITED，送出時間早於我們之後的 T，所以會排在 R02 之後、T03 之前。
3. 之後依序：T03 → T05 → T07 → T01 → T11 → X01b → T13 → T14 → T06 → T08 → T15 → T16 → T17 → T18 → T21 → T22 → T25 → T26 → T27 → T28 → T33 → T34 → T35 → T36 → T37 → T38 → T39 → T40。

**R01/R02 的舊 deadline：**
- Slurm 記錄是 2026-12-19T22:00Z，使用者無權修改。
- 若 ws2 在 12/19 約 18:00Z 前都沒恢復，Slurm 會取消這兩個作業，紀錄變成 REVIEW。
- 下一個 tick 會自動提交已審查的 R01_r2/R02_r2（新 deadline 2099），不會重複執行。
- 新送出的作業排在 temp 的作業之後。

## 5. 剩餘 GPU 時間（三種時間分開）

**估算依據**（附錄 B 有細節）
- **5090，實測：**
  - R03（NFT，200 輪）33.9 分；R04（DDPO）37.4 分；
  - EVD 約 4 分（由 X04 推算：600 clips 加全部指標共 17.5 分）。
  - 合計：Standard NFT 變體約 38 分、DDPO 約 41 分，等於 YAML 中 5070 Ti 估計值的 **0.75 倍**。
- **5070 Ti：** 用 YAML 的 `minutes_estimate`（取自正式 5070 Ti 訓練，含 3 分載入、12 分 EVD）。延伸實驗還沒有任何作業在 5070 Ti 上跑過，誤差約 ±20%。

### 5.1 三種時間（從 14:45Z 起算）

| 範圍 | 實際運算（預估） | Slurm TimeLimit 總和（上限，非預期） | 排隊等待 |
|---|---:|---:|---|
| Lane 0 剩餘（X08 餘量 + 11 T + X99b） | **≈ 9.3 h** | 19.1 h | 目前 ws 上沒有他人排隊。今早 R03 曾等 3.3 h（04:25→07:44Z）。之後我們的作業接連執行，間隔 0–7 分（cron tick 粒度） |
| Lane 1 全部（R01、R02、X01b、27 T） | **≈ 25.5 h**（5070 Ti） | 45.3 h | ws2 何時恢復未知（要管理員）。恢復後前面還有 temp 的兩個 UNLIMITED 作業，時長無法估 |
| X99c 最終收尾 | ≈ 0.05 h | 0.5 h | 等 lane 1 全部結束 |

已完成項目的實測與 TimeLimit 對照：13 項實際共 **6.0 GPU-h**，TimeLimit 總和 28.7 h（比值 0.21）。把 TimeLimit 相加當成耗時，會高估約 5 倍。

### 5.2 三種資源情境

| 情境 | GPU-h | 預估完成時間（掛鐘） | 能完成的研究任務 |
|---|---:|---|---|
| **A. 只有 5090，照現行 plan** | ≈ 9.3 | 12/18 約 00:00Z（台灣 08:00），±1.5 h | 26/57；31 項留在 ws2 |
| **A′. 只有 5090，把 27 個 lane-1 T 改派到 5090**（要另一個審查 wave，本次未做） | ≈ 9.3 + 17.9 = **27.2** | 12/18 約 18:00Z | 53/57。X01b、R01、R02 依設計必須在 5070 Ti，所以 X99c 仍卡在 X01b |
| **B. 5090 + 5070 Ti，照現行 lane** | ≈ 9.3 + 25.5 = **34.8** | ws2 恢復後約 25.5 h（5090 跑完 9.3 h 後閒置） | 57/57 |
| **B′. 兩張卡，lane-1 的部分 T 改派到 5090**（要 wave） | ≈ 32.5（改派的部分在 5090 上比較快） | 若 ws2 現在恢復，約 16 h | 57/57 |
| **C. 實際與他人共用** | 同 B | ws2 恢復時間 + 約 1.4 h（R01/R02）+ temp 1608、1612 的未知時長 + 約 24 h | 57/57，前提是 ws2 恢復且途中沒有作業變成 REVIEW |

**情境 C 的已知事實**
- 叢集排程是 FIFO，所有作業優先權相同。我們每次新提交都排到隊尾，每條 lane 最多 1 個在排隊。
- 今天 5090 上唯一一次等待是 3.3 h。
- ws2 上已確定有 2 個他人作業會排在我們的 27 個 T 前面。

## 6. 尚未完成的實驗

44 項，不含待命重試。完整矩陣在附錄 A。

## 7. 七項核心數學研究 × 驗證層級

所有推導與預測都在 2026-12-17T04:40Z 凍結，早於任何延伸結果。MC 是合成資料的自洽檢查，不是訓練證據。

| 研究 | 理論/預測 | Monte Carlo | 真實 M3 資料 | Gradient-level | 正式訓練（200 輪級） | 缺口 |
|---|---|---|---|---|---|---|
| 為何 DDPO 幾乎不動（§1） | ✓ | ✓ 漂移/遊走比 0.98–1.04 成立 | X04 學習曲線 PASS | X08 DDPO vs NFT SNR（執行中） | T11/T12 lr、T13 KL 0、T14 16 timesteps（都在 ws2） | — |
| NFT reward hacking（§2） | ✓ | 部分：尖峰放大、雙線性加速成立；穩態傾斜沒有直接 MC | X05 探針 PASS、X04 PASS | X08（執行中） | T05/T06 lr、T07–T09 ref、T10 EMA；T03/T04 seed | §2 缺直接 MC |
| 1 Group size | ✓ | ✓（1/s 偏差；G = 2 發散） | — | X08（執行中） | 10 項：T19、T20、T23、T24 在 5090；T15–T18、T21、T22 在 ws2 | 「固定 GPU 時間」比較只能事後用 wall time 計算 |
| 2 Advantage 估計 | ✓ | ✓（7 種估計 × 6 種情境） | — | X08 per-estimator SNR（執行中） | T25–T28：shrink κ4、rank，都在 ws2 | pooled、loo、robust 只做離線分析，不訓練 |
| 3 Best-of-N | ✓ | ✓（U-統計量必要） | **X06 PASS**：4800 clips，N = 1–32，三模型 | N/A | N/A（推論選曲；RL + BoN 已包含在 X06） | X99b 彙整待跑；BoN + LCB 未做 |
| 4 Adaptive G | ✓ | ✓（缺 PNG） | — | 間接（X08 Gram） | T29、T30（5090，已排） | — |
| 5 Reward uncertainty | ✓ | ✓ | **X07 PASS**：M3 有 4 個 dropout（p 0.5）和 4 個 BN；9100 clips × 16 passes。但校準結論 **PROVISIONAL**：叢集上沒有 MATH §5 的 truth 定義。代理指標：pool Spearman(σ, \|dev\|) 0.31、probe 0.57 | N/A | **T31/T32 未實作**，PREREG 規定看 X07 校準再決定 | 需要人決定 |
| 6 Adaptive reference | ✓ | ✓。預測 T33 的對偶更新作用太晚、T34 η = 0.1 會振盪；PI 規則在玩具模型收斂 | — | — | T33、T34（ws2）；固定係數對照 T07–T09、T13 | PI 規則只做了 MC |
| 7 Prompt sampling | ✓ | ✓（IW 後殘餘偏移約 0） | — | — | T35–T40（ws2） | uncertainty、diversity、curriculum 抽樣未納入 |

- **MATH 文件本身：** §10.2 記錄「尚未經過獨立第二人審查」，這點仍然待辦。
- **Gradient-level：** 目前只有 X08 這一項。Study 4、6、7 沒有獨立的梯度層級實驗。

## 8. KL / reference coefficient 覆蓋

NFT 沒有 KL 項。對應的是 reference MSE 係數 `nft.reference_coefficient`，正式值 1e-4。

| 設定 | 狀態 |
|---|---|
| NFT 0 | **未納入** |
| NFT 1e-4（正式） | ✓：正式 A3，R01/R03 複製，T03/T04 seed 43/44 |
| NFT 1e-3 | **未納入** |
| NFT 1e-2 | ✓ T07（ws2） |
| NFT 1e-1、1 | ✓ T08（ws2）、T09（5090） |
| NFT 自適應（從 1e-4 起，δ 0.05） | ✓ T33（ws2） |
| DDPO kl_beta 0（正式 0.04） | ✓ **T13**（ws2） |
| DDPO 自適應 β（δ_KL 0.01，搭配 lr 2e-3） | ✓ T34（ws2） |

補上 NFT 0 和 1e-3，需要先寫 PREREG 修正案，再加一個經審查的 wave。本次照指示沒有做。MATH §2.2 的紀錄量顯示，1e-4 時 reference 項的梯度比 ≤ 8e-4。因此預期 0 與 1e-4 幾乎分不出差異，1e-3 才是有資訊量的點。這是推論，尚未驗證。

## 9. 各主題的部署狀態

| 主題 | 已部署 | 未實作 / 未部署 |
|---|---|---|
| CFG | 推論：X01（CFG 1 vs 7）PASS、X02（CFG 2/3/5/9 加多樣性）PASS；X01b（5070 Ti 的 CFG 1 對照）卡在 ws2 | **訓練 CFG（P3）**：要先證明相容性。CFG_PATH.md 指出 ACE-Step 的 CFG > 1 走 APG 路徑 |
| Best-of-N | X06 PASS（N = 1–32 × 3 模型）；X99b 彙整排在 lane 0 最後 | BoN 加不確定度（LCB）選曲 |
| Training timesteps | T14（DDPO 每個 clip 16 個 vs 4 個 timestep，ws2）；推論步數 X03（10/20/30/100）PASS | NFT 的 timestep 數沒有變化 |
| Learning rate | NFT：T05 1e-5、T06 4e-5（正式 1e-4），ws2。DDPO：T11 2e-3、T12 6e-3（正式 6e-4），T12 在 5090、T11 在 ws2；T34 是 2e-3 加自適應 β | 更高的 NFT lr、更低的 DDPO lr 不在計畫內（依設計） |
| Adaptive reference | T33（NFT）、T34（DDPO），都在 ws2 | PI 規則的實訓 |
| Combined Optimization | — | **未實作**。PREREG 規定在第一輪證據出來後，以修正案加入（P4） |
| 其他缺口 | — | R03/R04 的 EVD：PREREG A1 寫「wave 24b 另立 item」，但 plan 裡沒有 |

## 10. 收尾自動化

| 項目 | 是否自動 | 說明 |
|---|---|---|
| 每個訓練變體的評估（EVD on D100） | ✓ | 在同一個 T 作業裡、同一節點、訓練完立刻執行 |
| Benchmark 表（CSV/JSON） | ✓ | X99b 中途彙整一次；X99c 在 48 項全部結束後做最終版 |
| Checkpoint 保存與 manifest | ✓（保存） | 每個 T 在 /shared 存 r0/50/100/150/200 checkpoint，X99c 寫 `CHECKPOINT_MANIFEST.csv`（含 sha256）；**沒有**叢集外備份 |
| 隱私掃描後的 publish 資料夾 | ✓ | X99c 的 `publish/`：不含 WAV、不含 checkpoint、不含 prompt/ytid |
| 圖表 | ✗ | collect 不產生任何圖；現有繪圖程式只有本機 P1a（正式資料） |
| GitHub push | ✗ | 叢集沒有 GitHub 憑證；要人工複製、隱私檢查後推到 PR #2 |
| 報告文件更新 | ✗ | 人工 |

另外，X99c 只有在 lane 1 的 28 項都結束（PASS 或 FAIL）後才會執行。

## 11. 自主運作與停滯風險

**不依賴 Claude：**
- cron 每 10 分鐘執行 `advance.py`，跑在帳號自己的 crontab 下。
- 程式裡唯一和 Claude 有關的 `check()`，只對公開分支做 `git ls-remote`，失敗也會被吞掉，不影響提交。
- Claude 額度用完或對話結束，lane 0 都會照樣把 11 項跑完。

**會造成大量停滯的條件：**

1. **（高）ws2 下線：31 項卡住。**
   - X99c 的 after_ended 名單包含 27 個 T 和 X01b，所以 ws2 不恢復，最終的 benchmark、manifest、publish bundle 就永遠不會產生。
   - 即使把 T 改派到 5090，X01b 依設計只能在 5070 Ti 上跑，X99c 仍然會卡住。
   - 依使用者政策，目前是在等待；不是 bug。
2. **（中）任何一項以 REVIEW 或 MISSING 結束，X99c 就會停住（needs a look）。**
   - 例如作業跑到一半節點掛掉，作業消失又沒有結果檔。
   - 只有 R01–R04 有預先審查的重試槽，T 與 X 項目都沒有，所以需要有人寫一個經審查的 `_r2`。
   - ws2 有反覆 Not responding 的紀錄，lane 1 的風險是真的。
3. **（低）T31/T32** 要等 X07 的校準結論，目前是 PROVISIONAL，需要人決定。
4. **（資訊）DONE 不會自動寫入。** 17 個舊 item 永遠沒有紀錄，所以 cron 會一直空轉，不會提交任何東西，無害。「全部完成即停止」要由人確認後手動停。
5. **沒有連鎖停滯：**
   - T 項目之間沒有相依，只依賴已 PASS 的 XS_smoke_train 與 X00；
   - X99b 只依賴已 PASS 的 X06。
6. **磁碟：** /shared 剩約 13 TB；ext 目前 56 GB。X08 的暫存每個狀態最多約 34 GB，跑完會清掉。

---

## 附錄 A：Experiment Matrix（61 項）

**共同設定：**
- 正式設定：ACE-Step 1.5 Base，LoRA r 8，M3 reward，G = 4，200 輪，CFG 1，50 步，10 秒器樂，seed 42。
- DDPO 正式值：lr 6e-4，kl_beta 0.04。NFT 正式值：lr 1e-4，ref 1e-4。
- 「5090 估」由實測換算；「5070 估」是 YAML 估計值；「TL」是 Slurm TimeLimit（分）。

**相依代號：**
- **S**：XS_smoke_train + X00_devset，兩者都已 PASS。
- **Xs**：XS_smoke + X00，已 PASS。
- **F**：正式 Expr4 的 smoke-train，已 PASS。

### A.1 已完成（實測）

| ID | 目的 | GPU | 實測（分） | TL |
|---|---|---|---:|---:|
| R03_nft_rep5090 | 正式 NFT 同 seed 複製（5090）。第 200 輪 val M3 −0.63（正式 5070 Ti 為 −0.245）；PREREG 的「M3 > −0.6」門檻**未達**，頻譜部分尚未分析 | 5090 | 33.9 | 240 |
| R04_ddpo_rep5090 | 正式 DDPO 同 seed 複製（5090）。第 200 輪 val M3 −1.30（正式為 −0.928）；預先登錄的判定尚未分析 | 5090 | 37.4 | 240 |
| XS_smoke | 所有推論類型的 GPU smoke | 5090 | 2.1 | 60 |
| XS_smoke_train | 所有訓練 hook 的 smoke；peak VRAM 14.4 GB | 5090 | 14.8 | 53 |
| X00_devset | D100 開發集（n = 100）加 LOCK | 5090 | 0.5 | 60 |
| X01_cfg_1v7 | 3 模型 × CFG 1/7 × D100 | 5090 | 17.4 | 90 |
| X02_cfg_grid | CFG 2/3/5/9 劑量反應 + 多樣性 | 5090 | 50.9 | 180 |
| X03_steps | 推論步數 10/20/30/100 的品質–時間 Pareto | 5090 | 30.0 | 120 |
| X04_lcurve | r050/100/150 學習曲線 | 5090 | 17.5 | 60 |
| X05_m3probe | 21 種擾動下的 M3/CLAP 探針 | 5090 | 10.6 | 90 |
| X06_bonpool | Best-of-N 池（4800 clips） | 5090 | 135.3 | 330 |
| X07_m3uncert | M3 MC dropout（T = 16） | 5090 | 7.2 | 180 |
| X99a_collect | 中途彙整：12 個實驗、96 列 benchmark、24 個 checkpoint 檔 | 5090 | 0.05 | 20 |

### A.2 未完成

除非另外註明，訓練項都是 200 輪、G = 4，且都包含 EVD。

| ID | 方法 | 只改這一項 | 研究問題 | GPU | 輪數 | 相依 | 5090 估 | 5070 估 | TL | 狀態 |
|---|---|---|---|---|---|---|---:|---:|---:|---|
| X08_gradbank | DDPO + NFT | 4 狀態 × 32 prompts × 16 樣本 | Study 1/2 SNR；DDPO vs NFT | 5090 | — | XS_smoke_train | 剩約 75 | — | 195 | RUNNING |
| T04 | NFT | seed 44 | seed 變異；hacking 是否重現 | 5090 | 200 | S | 38 | 51 | 77 | PENDING 1632 |
| T02 | DDPO | seed 44 | seed 變異 | 5090 | 200 | S | 40 | 54 | 81 | 待提交 |
| T12 | DDPO | lr 6e-3 | DDPO 是否只是步長太小 | 5090 | 200 | S | 40 | 54 | 81 | 待提交 |
| T09 | NFT | ref coef 1 | reference 能否防止低通漂移 | 5090 | 200 | S | 38 | 51 | 77 | 待提交 |
| T10 | NFT | old decay none | EMA old policy 的角色 | 5090 | 200 | S | 38 | 51 | 77 | 待提交 |
| T19 | DDPO | G 8 | Study 1：固定輪數（1600 rollouts） | 5090 | 200 | S | 65 | 87 | 131 | 待提交 |
| T20 | NFT | G 8 | Study 1：固定輪數 | 5090 | 200 | S | 61 | 81 | 122 | 待提交 |
| T23 | DDPO | G 32 | Study 1 | 5090 | 25 | S | 38 | 50 | 75 | 待提交 |
| T24 | NFT | G 32 | Study 1 | 5090 | 25 | S | 35 | 47 | 71 | 待提交 |
| T29 | DDPO | 兩階段自適應 G（800 rollouts） | Study 4 | 5090 | MC 預測約 155 | S | 43 | 57 | 86 | 待提交 |
| T30 | NFT | 兩階段自適應 G | Study 4 | 5090 | MC 預測約 155 | S | 40 | 53 | 80 | 待提交 |
| X99b_collect | — | 中途彙整 | BoN 與已完成項目 | 5090 | — | X06 | ~1 | — | 20 | 待提交（lane 0 最後） |
| R01_nft_rep5070 | NFT | 正式同 seed 複製 | 5070 Ti 上的 run-to-run 變異 | 5070 Ti | 200 | F | — | ~40 | 240 | PENDING 1615（ws2 down） |
| R02_ddpo_rep5070 | DDPO | 正式同 seed 複製 | 同上 | 5070 Ti | 200 | F | — | ~43 | 240 | PENDING 1616（ws2 down） |
| T03 | NFT | seed 43 | seed 變異；hacking 是否重現 | 5070 Ti | 200 | S | 38 | 51 | 77 | 受阻 ws2 |
| T05 | NFT | lr 1e-5 | 較小 lr 能否避免塌縮 | 5070 Ti | 200 | S | 38 | 51 | 77 | 受阻 ws2 |
| T07 | NFT | ref coef 1e-2 | reference 約束 | 5070 Ti | 200 | S | 38 | 51 | 77 | 受阻 ws2 |
| T01 | DDPO | seed 43 | seed 變異 | 5070 Ti | 200 | S | 40 | 54 | 81 | 受阻 ws2 |
| T11 | DDPO | lr 2e-3 | DDPO 是否步長太小 | 5070 Ti | 200 | S | 40 | 54 | 81 | 受阻 ws2 |
| X01b_ctrl_5070 | 推論 | 3 模型 × CFG 1 × D100 | 5070 Ti 對照、跨 GPU 差異 | 5070 Ti（必須） | — | Xs | — | ~20 | 90 | 受阻 ws2 |
| T13 | DDPO | kl_beta 0 | KL 是否拖住 DDPO | 5070 Ti | 200 | S | 40 | 54 | 81 | 受阻 ws2 |
| T14 | DDPO | 每個 clip 16 timesteps | 更多 likelihood 項 | 5070 Ti | 200 | S | 57 | 76 | 114 | 受阻 ws2 |
| T06 | NFT | lr 4e-5 | 較小 lr | 5070 Ti | 200 | S | 38 | 51 | 77 | 受阻 ws2 |
| T08 | NFT | ref coef 1e-1 | reference 約束 | 5070 Ti | 200 | S | 38 | 51 | 77 | 受阻 ws2 |
| T15 | DDPO | G 8 | Study 1：固定 rollouts（800） | 5070 Ti | 100 | S | 38 | 51 | 77 | 受阻 ws2 |
| T16 | DDPO | G 16 | Study 1：固定 rollouts | 5070 Ti | 50 | S | 38 | 50 | 75 | 受阻 ws2 |
| T17 | NFT | G 8 | Study 1：固定 rollouts | 5070 Ti | 100 | S | 36 | 48 | 72 | 受阻 ws2 |
| T18 | NFT | G 16 | Study 1：固定 rollouts | 5070 Ti | 50 | S | 35 | 47 | 71 | 受阻 ws2 |
| T21 | DDPO | G 2，prompt 順序重複 | Study 1 | 5070 Ti | 400 | S | 42 | 56 | 84 | 受阻 ws2 |
| T22 | NFT | G 2，prompt 順序重複 | Study 1 | 5070 Ti | 400 | S | 40 | 53 | 80 | 受阻 ws2 |
| T25 | DDPO | advantage shrink κ 4 | Study 2 | 5070 Ti | 200 | S | 40 | 54 | 81 | 受阻 ws2 |
| T26 | NFT | advantage shrink κ 4 | Study 2 | 5070 Ti | 200 | S | 38 | 51 | 77 | 受阻 ws2 |
| T27 | DDPO | advantage rank | Study 2 | 5070 Ti | 200 | S | 40 | 54 | 81 | 受阻 ws2 |
| T28 | NFT | advantage rank | Study 2 | 5070 Ti | 200 | S | 38 | 51 | 77 | 受阻 ws2 |
| T33 | NFT | 自適應 ref（dual，δ 0.05） | Study 6 | 5070 Ti | 200 | S | 38 | 51 | 77 | 受阻 ws2 |
| T34 | DDPO | lr 2e-3 + 自適應 β（δ 0.01） | Study 6（與 T11 配對） | 5070 Ti | 200 | S | 40 | 54 | 81 | 受阻 ws2 |
| T35 | DDPO | 均勻抽樣（可重複） | Study 7 對照 | 5070 Ti | 200 | S | 40 | 54 | 81 | 受阻 ws2 |
| T36 | NFT | 均勻抽樣 | Study 7 對照 | 5070 Ti | 200 | S | 38 | 51 | 77 | 受阻 ws2 |
| T37 | DDPO | 難度抽樣 + IW | Study 7 | 5070 Ti | 200 | S | 40 | 54 | 81 | 受阻 ws2 |
| T38 | NFT | 難度抽樣 + IW | Study 7 | 5070 Ti | 200 | S | 38 | 51 | 77 | 受阻 ws2 |
| T39 | DDPO | 學習進度抽樣（無 IW） | Study 7 | 5070 Ti | 200 | S | 40 | 54 | 81 | 受阻 ws2 |
| T40 | NFT | 學習進度抽樣（無 IW） | Study 7 | 5070 Ti | 200 | S | 38 | 51 | 77 | 受阻 ws2 |
| X99c_collect | — | 最終 benchmark、manifest、publish | 最終收尾 | 5090 | — | 48 項結束 | ~2 | — | 30 | 等相依（T03） |
| R01_r2、R02_r2 | — | R01/R02 的重試槽 | 只在原作業結束仍未 PASS 時才提交 | 5070 Ti | 200 | F | — | ~40 | 240 | 待命 |
| R03_r2、R04_r2 | — | — | 原作業已 PASS | — | — | — | — | — | 240 | 不需要 |

**計畫中但未部署：**
- T31/T32：LCB reward。
- Combined Optimized DDPO/NFT。
- 訓練 CFG。
- NFT ref 0 與 1e-3。
- R03/R04 的 EVD。

## 附錄 B：估算依據

1. **5090 實測：**
   - R03：07:44:39 → 08:18:35Z，33.9 分。開始時間由前一個 log 結束推算，「fresh start」在 07:45:31。
   - R04：08:18:36 → 08:56:00Z，37.4 分。
   - 依據是 job log 時間戳；叢集的 Slurm accounting 關閉，查不到 sacct。
2. **EVD（5090）：** X04 的 600 clips 加全部指標（M3、CLAP、KL-PaSST、FAD、頻譜）共 17.5 分，約 2.9 分/100 clips；加上載入，約 4 分。
3. **5090 變體估計：** Standard NFT ≈ 34 + 4 = 38 分 = 0.745 × 51；DDPO ≈ 37 + 4 = 41 分 = 0.76 × 54。其他變體一律用 0.75 × YAML 估計值。T04 跑完後可以直接驗證這個係數。
4. **5070 Ti 估計：** YAML `minutes_estimate` 的註解寫明，數字取自正式 5070 Ti 訓練，含約 3 分載入、約 12 分 EVD。延伸實驗沒有 5070 Ti 實測。
5. **X08 剩餘時間：**
   - DDPO 狀態實測每個 prompt 41 s，第 1 個狀態從開始到線性檢查約 24 分。
   - NFT 每個樣本 3 個梯度分量（DDPO 是 2 個），每個 prompt 估 41–55 s。
6. **作業間隔：** 佇列每條 lane 保持 1 個待命，前一個結束後 Slurm 立即啟動下一個，實測間隔 0–7 分。計入 cron 10 分粒度後，每項約加 ≤ 1 分。
7. **TimeLimit：** 等於 ceil(1.5 × 5070 Ti 估計值)，是上限，不是預期耗時。
