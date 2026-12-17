# 對 INDEPENDENT_REVIEW_TEMPORAL.md 的回應(2026-12-14 21:30;任何 T3 資料之前)

**結果:** 1 個 MAJOR 與 12 個 MINOR 全部處理或揭露。沒有修改任何已鎖定的程式(`output_dev_proxy.py` 雜湊不變);T3 / factorial 的驗收門檻沒有變動。

| 項目 | 處理 | 位置 |
|---|---|---|
| M1 讀法沒有以 G 為條件 | 增補：G 比在 [0.75, 2] 才用三段讀法，否則記「偏離混淆」;報告與「同 G 的未約束 A6」的 $T_5$ 差;PDA6 − DMA6 只在 G 比 ∈ [1/1.3, 1.3] 時歸因 | T3_TEMPORAL_PREREG §9 |
| m1 泛函排序過度推論 | 改寫，列出拿掉 A6 後的值(作者重算一致) | TEMPORAL_TRUST_REGION §6 |
| m2 分區雜訊 | 改為 $\sqrt{T/|B_k|}$(tail 約 2.4 倍) | 同上 §4、§7 |
| m3 命題 4 的反例 | 加入 lr 2.5e-6 的 A6 點 | 同上 §3、§7 |
| m4 prompt 組不同 | 改用 34 個共同組;程式記錄組數(作者重算:0.394,ρ 0.76 / 0.74) | trust_region_numbers.py、§5 |
| m5 RB2 前提 | 補前提，「所以」改為假說，加註鑑別力低(兩剖面 ρ 0.90) | §5 |
| m6 跨卡的 A0 差 | qvd 只對 seed 46(同卡型)算 X − A0;seed 42 的 A0 對比只用 a0_benchmark | quality_vs_deviation.py |
| m7 濾波器組 | 揭露(程式已鎖定，不改) | T3_TEMPORAL_PREREG §9 |
| m8 代理量由靜音主導 | 揭露兩種 floor 的 $T_5$;(P) 的 r 不讀成「與 A6 一樣集中」,兩種 floor 都報告 | 同上 |
| m9 種子檢查是軟性的 | 讀法規定必須 24 / 24 相同 | 同上 |
| m10 V2 程式未鎖定 | 存為 `code/proxy_validity_v2.py`,補記雜湊;重跑數值完全相同 | 同上 |
| m11 r 超出 [0, 1]、對照組不確定性 | 加標籤;(F) 若執行，同 job 重量同 seed 的 A3 / A6 並做配對狀態 bootstrap;單 seed 讀法只算描述 | 同上 |
| m12 卡型與節點 | 兩個 seed 用同一條 25% 規則;兩個 seed-46 job 都做逐位元比對;報告雜訊下限的 $T_5$ | 同上 |
| style s3–s8 | 用語修正、補 convexity 一句、max 期望值 | TEMPORAL_TRUST_REGION |
| style s9、s11 | 註明 CI 以 128 個狀態為條件;$T_5$ 為 5 秒、RM 尾段為 6 秒 | TEMPORAL_PROFILE_RESULTS |
| style s10 | A6 改用空心點，標題列出卡型 | fig/quality_vs_deviation_preA0.png |
| style s2、s13 | s2 是一格的捨入，不改;s13 的 R0A6 sidecar 不在本機，維持由 job 名稱判斷 | — |
| style s1 | 不影響數字，未改 | — |
