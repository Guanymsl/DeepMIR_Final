# 未完成與未來研究路線(2026-12-21 05:50Z = 13:50 台灣;18:00 再更新)

> 18:00 快照 = commit `496c7c2`。§1 的 GPU 表與 Phase 3 s43/s44、P3E、26j 的狀態是快照後更新(截至 2026-12-21 12:00Z = 20:00 台灣);s44 結果標「18:00 快照後追加(s44 正式 test 12/21 18:18 完成)」。

口頭報告(12/22)之後研究繼續進行，直到下週交書面報告。所有遠端工作都由實驗室既有的 cron controller 自動接續，不依賴筆電。

**狀態分類**
- **已部署**:已經在遠端排程，會自動執行。
- **待審查**:已實作並測試，正在做獨立審查。
- **待授權**:需要組員同意。
- **待實作**:還沒有程式。

時間為台灣時間的估計。

## 1. 目前兩張 GPU 的實際工作(18:00 快照後更新：截至 2026-12-21 12:00Z = 20:00 台灣)
| GPU | 執行中 | 之後 |
|---|---|---|
| RTX 5090(lane 0) | `P3E_R3_s44_S2` | 依 controller 排程 |
| RTX 5070 Ti(lane 1) | `P2_RSF_ts39_s42` | `P2_RSF_p8bstd_s42`,以及 P3E 的 checkpoint 評估;依 controller 排程 |

## 2. 各研究項目
| 項目 | 研究目的 | 實驗設計 | 狀態 | 預計完成 | 預期能回答的問題 |
|---|---|---|---|---|---|
| **Phase 3 s43/s44**(26d,amendment A4) | s42 的 near-Base 結果是否跨 seed 一致 | R0/R1/R2 原規格,seed 43、44 各 50 updates + 100-prompt test;raw/EMA 檢查點評估 | 已完成(18:00 快照後追加(s44 正式 test 12/21 18:18 完成)) | s43 已完成;s44 統計 12/21 18:18(台灣)完成 | R0 EMA u50 的 GQ PASS(+0.005)是不是單一 seed 的偶然 → 答：不穩健，在 s43、s44 都沒有重現;三 seed 每組都「非劣、無獨立改善」,raw u50 朝低通方向小幅移動(`phase3/docs/P3_THREE_SEED_RESULTS_20261221.md`) |
| **26e** matched-LR 複驗 gate | 先前因 feature 檔相容問題 FAIL 的三個 gate 重新判定 | 同目標重試(lane 0),在 Phase 3 之後 | 已部署 | 約 18:30;gate 通過時複驗最晚 12/22 03:45 | matched LR 的差異能不能跨 seed 重現 |
| **26f** Rubric 單因素加法 | Rubric recipe 中哪一個單一改變會讓 NFT 崩壞 | formal NFT 125 updates,每次只加一個因素：pooled advantage、lr 3e-4、c_ref 1e-3、39 timesteps、P=8 batch-std;與 LOO 合成部分 2⁴ 因子設計 | 已部署，執行中 | 4 個短臂約 17:30;ts39/p8bstd 在 Phase 3 統計之後(12/22 上午) | approx 的崩壞主要來自哪個因素(單 seed、描述性) |
| **26f** Cross-matched regularization | DDPO 幾乎不動，是不是因為它的 KL 比 NFT 強很多 | NFT 用 DDPO 等強度的 c_ref 4.428e-3;DDPO 用 NFT 等強度的 β 9.03e-4 | 已部署(排在 Phase 3 s44 之後) | 約 12/21 20:00 | 正則化強度能不能解釋兩種方法的差異 |
| **26g** Adaptive Reference V2 | V1 控制器(pi/dual/prop)的 c 會震盪 | 兩種新控制器:`pi_rl`(c 下限 0.1 + log-c 速率限制)、`pi_ema_db`(再加 EMA 漂移訊號與死區);同卡對照 c=3、pi、dual、prop,各 200 updates | 已部署 | 約 12/21 22:00–12/22 01:00 | 加限制後 c 能否不撞上限也不震盪，同時 M3 不劣於 c=1(預註冊 gate G1–G3) |
| **26h** ACE-Step v1 DDPO | v1 先前只有 NFT;補上 DDPO 才能做 v1 vs 1.5 的完整比較 | Flow-SDE DDPO 移植到 v1 後端;smoke(rollout/replay parity = 0)→ s42 → s43/s44 | 已部署(05:57:47Z) | 排在 Phase 3 s44、26e gate、26f XM 之後，約 2.9 GPU-h(12/21 夜間) | v1 上 DDPO 是否同樣穩定;backbone 差異是否與方法有交互作用 |
| **26i** Matched-shape regularization | 把 DDPO 的 KL 改寫成加權 velocity MSE 後，差別在權重形狀還是強度 | DDPO 用 KL / 不加權 MSE / 加權 MSE;NFT 用不加權 / 加權 MSE;另有 checkpoint 梯度診斷 | 已部署(wave 26i,06:16:31Z,獨立審查 ADOPT) | 審查通過後部署，約 4.4 GPU-h | 時間步權重 w_k 的形狀是否影響穩定性 |
| **26i** Rubric 完整移植 | 26f 只測得到現有程式支援的因素;論文 recipe 還有 LoRA r32/α64、40 步/shift 3、EMA 評估 | 組員分支的移植與修正：5070 Ti 單因素(r32α64、40/3、EMA 0.9 含 EMA 評估);5090 full recipe pilot(25 updates)→ gate → 全程 | 已部署(wave 26i,06:16:31Z,獨立審查 ADOPT) | 審查通過後部署;full 全程(520 分)超出 lane 0 的 600 分上限，只在 pilot gate 通過時才另批以可續跑分段部署 | 在忠實重現 Rubric recipe 時，崩壞是否仍然發生 |
| **P3E**:延長到 100/200 updates | Phase 3 在 u50 幾乎沒動，是否只是訓練量不足 | 從 u50 狀態複製後繼續訓練，設定完全不變;機械式 plateau gate 決定是否延長到 200 | 組員已同意(12/21),隨 wave 26j 部署中(獨立審查中)→ 18:00 快照後更新：已部署(wave 26j,2026-12-21 09:53Z);截至 12:00Z 9 個 R0–R2 fork 全 PASS、GATE_ENT_s42 OPEN;尚無結果 | 組員同意後約 21.7–41.7 GPU-h;依 controller 排程 | reward 改善會不會隨訓練量出現，品質是否同時守住 |
| **P3E**:Audiobox-only(R3) | 判斷 R1/R2 的效果來自 M3 還是 Audiobox | R3 = z_Audiobox,協定同 R0–R2,seed 42/43/44 | 組員已同意(12/21),隨 wave 26j 部署中(獨立審查中)→ 18:00 快照後更新：已部署;截至 12:00Z R3 s42/s43 S1–S3 PASS、5090 正在跑 `P3E_R3_s44_S2`;尚無結果 | 同上 | Audiobox 單獨作 reward 的行為 |
| **P3E**:raw/EMA、matched effective update | EMA .99 是否掩蓋了 raw 權重的移動;不同設定是否只是有效步長不同 | 延長段的 raw/EMA 檢查點評估;以 LoRA 位移與 AdamW 有效步長對齊比較 Phase 3 與 Phase 2 | 組員已同意(12/21),隨 wave 26j 部署中(獨立審查中)→ 18:00 快照後更新：已部署;尚無結果 | 同上 | 「接近 Base」是 LR/EMA/步數造成的，還是 reward 定義造成的 |
| **EMA evaluation(train_variant)** | `train_variant` 目前不評估 EMA 權重(26f 審查發現) | Rubric 移植已實作自己的 EMA 評估;train_variant 版本留待後續批次 | 待實作(train_variant 版) | 下週 | — |
| **B3 診斷補完** | 目前 B3 不支援 rubric 與 v1 checkpoint,也沒有 on-policy NFT B3 | 需要新程式 | 待實作 | 下週 | collapse checkpoint 的梯度組成 |
| **Phase 3 真人盲聽(20 prompts)** | Phase 3 的模型在人耳上是否有差異 | 獨立的後續研究;不更動已部署的三模型正式問卷 | 待實作 | 下週 | 真人偏好 |

18:00 快照後註記：表中其他項目的「預計完成」是 18:00 前的估計，沒有重新估;實際時間依 controller 排程。

## 3. 時程摘要
- **12/21 18:00:** 口頭報告資料的正式快照(自動凍結 + 本資料夾更新)。
- **12/21 夜間:** Phase 3 s43 已出(9 個比較全為 NONINF,s42 的 R0 PASS 未重現)、18:00 快照後追加(s44 正式 test 12/21 18:18 完成):s44 已出，9 個比較全為 GQ NONINF,三 seed 彙整完成;26e gate、26f cross-matched 執行;5070 Ti 執行 RSF 與 AR2。
- **12/21 夜間–12/22:** 26h、26i(已部署)在 5090 上接續;26j(XM/RSF/Rubric 單因素 s43/s44 複驗 22 項 + P3E 102 項)獨立審查通過後部署(18:00 快照後更新：已於 2026-12-21 09:53Z 部署，Part A 22 項 + P3E 102 項);AR2/REG 的複驗 gate(26j Part B)尚在實作(18:00 快照後：實作/審查中，未部署)。
- **下週書面報告:** 整合 Phase 3 多 seed、26f–26i 結果;Rubric 完整移植的 pilot gate 結論。

## 4. 不會做的事
- 不修改組員原始 Phase 3 規格與 50-update 正式結果。
- 不用 test set 調參或挑選 checkpoint;不放寬 GQ(FAD 上界 +.50;+.51 仍判 FAIL)。
- 不改正式盲聽問卷;不公開匿名音檔代號與模型的對照。
