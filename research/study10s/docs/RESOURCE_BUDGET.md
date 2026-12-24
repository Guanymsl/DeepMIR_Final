# RESOURCE_BUDGET:GPU 使用與排程(公開版)

**現況:**
- 使用者已正式取消自行設定的 GPU 分鐘上限。ledger 繼續記帳，只用於報告，不再擋實驗。
- 使用者已授權把 controller 期限延到 2026-12-18 10:00(+08),由 Phase 20 部署時寫入。
- 所有 GPU 工作仍然經過單一 controller 排程、每個新項目都要經過獨立審查，而且不搶其他使用者的卡。

## 硬體
| lane | GPU | 狀態 |
|---|---|---|
| 0 | RTX 5090 | 被其他使用者的長時間 job 占用;controller 等它合法空出來才送 job |
| 1 | RTX 5070 Ti | 可用 |
| 2 | RTX 5070 Ti | 可用 |
| 筆電 | RTX 4050 | 評估用(Audiobox、CLAP、MuQ、PaSST、vocal check) |
| CPU | 筆電 CPU、實驗室登入節點 | 數學、MC、離線分析;學校 CPU 叢集目前連不上 |

## 用量
- ledger 記帳 3488 GPU-min,截至 Phase 19 為止。規則：訓練類 job 依預約分鐘計，生成類依實際分鐘計，失敗的 job 也照預約計。
- 估計實際執行時間約 2220 GPU-min,涵蓋 29 個 job。叢集沒有 Slurm accounting,這個數字是用 ticket 時間到 log 時間近似的。

## 尚未完成、不依賴新版 RM 的 GPU 項目
| 項目 | lane | 估計 GPU-min | 狀態 |
|---|---|---|---|
| 10 秒 A3 / A1 真實模型 smoke | 1 + 2 | 約 40 | Phase 20 |
| G = 2…32 生成效率與 VRAM | 1 + 2 | 約 50 | Phase 20 |
| 梯度庫(投影誤差、數值正確性、離線重組與直接 backward 一致性驗證，以及 estimator × G × adaptive G × reward 不確定性比較) | 1 + 2 | 約 150 以上 | Phase 21 |
| BoN 候選池擴到 N = 32(320 首) | 1 或 2 | 約 11 | 待打包 |
| A0 在 dev_screen_instr 78 題上的參照面板 | 1 或 2 | 約 4 | 待打包 |
| 10 秒 MQAScore(320 首器樂池，擴池後 640) | 1 或 2 | 約 20–40 | 待打包，需要審查 |
| 30 秒 Temporal seed 42 剩下三項(登記條件要求和 5090 上的 seed 42 臂同卡) | 0 | 890 | 等 5090 |
| 30 秒 fair_long s43 / s44 在 5070 Ti 上的重複 | 1 + 2 | 640 | HOLD(價值低,5090 版本已 PASS) |
