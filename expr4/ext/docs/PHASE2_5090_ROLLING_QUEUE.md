# Expr4 RTX 5090　48 GPU-hours 滾動批次

兩張 5070 Ti 離線後，後續訓練、可等價的回放與評估優先放 RTX 5090。既有 R03/R04 已完成 5090 s42 的重跑。R01/R02/X01b 的目的仍是 5070 Ti 硬體對照，保留原卡型、原本排程和命名。等待這些作業的 X99c 不作為 5090 新工作的依賴。

以下為 48 GPU-hours 預計工作量，沿原 96 GPU-hours 總上限分波。排程使用既有 Controller、Slurm 與鎖定資料。時間基準為本階段觀測的約 40 分鐘／200 輪，600 輪保守估 120 分鐘；實際以每次 `STATUS` 收斂。每一波保留 per-job 時限，長短批次的實際 GPU-hours 都入總帳。

| 批次 | 預估 GPU-hours | 內容及觸發條件 |
| --- | ---: | --- |
| 25d 現在可執行 | 8 | DDPO `β=.02` 的 s43/s44（T01/T02 為原正式對照），Q4 同版弱 reference 基線，三個 s42 reference 探針 `c=.3/.6/3`，及兩個固定 600 輪正式 DDPO 長程錨點。 |
| Q4 跨 seed | 4 | s43/s44 各補三個缺失因子格，原弱 reference 高 LR 控制從原同 seed checkpoint/EVD 重用。須先回收 1681、同版弱 baseline，並確認訓練指紋、批次差異與探索 gate。 |
| tuned DDPO 長程 | 4 | `β=.02` 的 s43/s44 各 600 輪，和 25d 的同 seed 正式錨點配對。須先通過原 GQ 品質門檻與 replay guard，接受「證據不足」結論。 |
| NFT 長程強度邊界 | 8 | 以既有 reference 探針與 Q4 選至多兩個有辨識力的設定，固定 s43/s44 與 600 輪，對照 reward 回復、音訊品質及過度正則化。須確認具配對意義；不補盲目的完整 grid。 |
| 確認性長程 | 16 | 至多四組預先凍結的同 seed 雙臂比較（600 輪），只採通過開發 gate 的設定；正式持出集僅在模型與分析凍結後解鎖。 |
| Robustness 與完整評估 | 6 | 兩組 matched protocol 的 400 輪雙臂對照，以及規格一致的音訊評估；僅對出現的具體不穩健現象安排，避免與前四批重複。 |
| 機制／量測複現 | 2 | B3 次 seed 與 X05 階段性擴樣，前提是初批通過數值對齊或具可驗證的來源效應。 |

25d 的 8 個條目，Slurm time limit 合計 830 分鐘。`P2_Q4_modern_base_s42` 保持正式訓練超參數不變，使用與 T06/T09/1681 一致的 extension runtime，專門診斷批次與程式版本對交互作用的敏感度。`c=.3/.6/3` 各只改 reference coefficient。較長的正式 DDPO 以原有 200-prompt 順序循環，不更動 4-timestep 設定與 replay guard，並先等短程同 seed 結果。

後續批次只有通過相應科學 gate 才成為可提交的 Slurm 工作。承諾帳以實耗加未完成作業的整筆 time limit 保守計算；不因目標是 48 小時而對失敗的處理臂強行補跑。`seed` 在既有 Controller 登記層使用 42 作固定命名空間，真正的訓練 seed 由簽章 bundle 裡的實驗 YAML `overrides.seed` 決定。
