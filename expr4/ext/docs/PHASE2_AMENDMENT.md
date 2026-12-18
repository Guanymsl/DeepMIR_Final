# Expr4 Phase 2 快照與修訂預註冊

2026-12-18，工作樹起點 `7e1c6b8`。本修訂遵循已核准的 rolling waves，總 GPU active 時間上限 96 小時、最多 56 條新增正式訓練軌跡。CPU 診斷、X05/X06/X08/X09 回收可分開進行。本機 scorer 進場只限制該 scorer 的本機正式執行。R01/R02/X01b/X99c 硬體對照及 X07 uncertainty 校準各自有 gate。

## P0　學習率與 reference 的 2×2

固定同一 5090 Base、s42、相同正式 train lock、G4、200 optimizer updates、800 rollout、50 inference steps、CFG=1、每 clip 四個 timestep、rank8/alpha8。比較 LR `{4e-5,1e-4}` × reference `{1e-4,c*}`。X01 的正式模型開發集評估用於描述；主要 factorial 的 1e-4／1e-4 穩定比較須同 5090 的 R03 以及同 D100 的 X09。先用 immutable manifests 比對資料、base、adapter init、rollout 和 evaluator；若 R03/X09 缺失，鎖定其 off-device 敏感性分析資格，主 2×2 不混搭。相容的 T06（低 LR／弱 ref）與 T07–T09、T42（高 LR／不同 ref）直接重用。

在讀取 T41／T42 分數之前凍結下列規則。保留 T41 `c=0` 作機制負對照。比較現有 `{1e-3,1e-2,1e-1,1}` 於 CFG1／D100、同 5090 的高 LR 結果。相對 X01 Base 作探索性篩選，要求點估計 CLAP 差 ≥ −.01、FAD 差 ≤ +.5、KL-PaSST 差 ≤ +.05；並要求對 R03/X09 的相同 metric 至少一項明顯回升或頻譜恢復，前提是 R03/X09 足以辨認該退化。符合者先選 FAD 較低，0.15 內視作同級，再選較小係數。T09 的 `1` 已通過與 X01 Base 比的點估計硬門檻。若沒有係數通過，保留單因子負結果與梯度診斷，不補 2×2 訓練。科學上基線重跑的不確定性透過成對區間報告，不採事後替換 c*。這些門檻是探索性 gate；D100 不充當最終 held-out。

`LR effect = [(y_low,weak−y_high,weak)+(y_low,strong−y_high,strong)]/2`。`Ref effect = [(y_low,strong−y_low,weak)+(y_high,strong−y_high,weak)]/2`。`interaction = (y_low,strong−y_low,weak)−(y_high,strong−y_high,weak)`。以同 prompt 重抽四個 cell，FAD 每次對 cohort 重算。額外以 Base 回復程度和超越 Base 區分。s42 先估案例層效果；通過品質門檻且有可否證交互或穩定品質恢復時，才加入 s43/s44，先重用相容的 formal T03/T04，補足保留的兩因子單元。先由 E2 預算重分配，分配後不超過總數與預算。

## P0　公平 DDPO 第一輪

使用相同 s42、凍結的資料/rollout/updates/TPS/evaluator，原固定 `.0006/.04` 做控制。既有高 LR `.002/.006` 與 β=0 兼作負對照。第一輪只準備兩個單因子點：LR `.0003`／β `.04`，LR `.0006`／β `.02`。這是計畫比較的兩個近鄰，保留 `.08` 給有 KL 過低證據的後續判斷。待部署項仍須通過新版 bundle、形狀/種子/資料、resume、checksum、重複提交檢查，以及既有獨立採納門檻。正式比較報 matched updates、rollouts、實際可比較 GPU time 及 sampler。

## 跨設備與資料

只有取得同一套 scorer 權重、正式 preprocessing 與授權後才運行 32-WAV parity。若無法把音訊或權重離開叢集，保留 A12 的無音訊統計及合成診斷，固定 WAV 使用已驗證的遠端評估器。現有 Formal、X05/X06 的 M3 都是訓練相關訊號。X07 的 16-pass 無外部排序真值時維持 BLOCKED。工作表與學習結論應引用 immutable receipt 和時間戳。
