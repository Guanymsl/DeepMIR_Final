# EXPERIMENT_MATRIX:10 秒正式專題與非時間延伸研究

**共同設定:**
- 10 秒、ACE-Step 1.5 base 固定，只訓練 LoRA(r8 / a8,q k v o);
- 50 steps、guidance 1、shift 1、instrumental = true、lyrics "[Instrumental]";
- 整段 reward(不做時間 credit);
- 所有臂用相同的 prompt、conditioning 與種子(seed_for("study10s", id, k));
- 只用純器樂 prompt。

## 正式臂(Track A)
| 臂 | 方法 | RM | lr | 訓練 prompt | 評估 | 狀態 |
|---|---|---|---|---|---|---|
| A0 | ACE-Step base | — | — | — | dev_panel_instr 20 題,k = 0 | 完成 |
| A3 | Standard DiffusionNFT(group 4) | 新版 RM(組員) | 依 screen_rules v2.1 在 dev_screen_instr 78 題上篩選 | train_instr 1314 | 同 A0,配對 | Pending(RM) |
| A1 | DDPO(group 4) | 新版 RM | 同上(DDPO 自己的網格) | train_instr 1314 | 同 A0,配對 | Pending(RM) |
| BoN-N | 從共用候選池用新版 RM 選擇,N = 1, 2, 4, 8, 16(若擴池則加 32) | 新版 RM | — | — | 同 A0;N = 1 是候選池上的期望值 | 候選池完成;選擇 Pending(RM) |

- **評估指標:**Audiobox PQ / CE / CU / PC、CLAP(unfused 與 HW3 music checkpoint)、MuQ-MuLan、KL-PaSST、FD-VGGish(小 n,不是 FAD)、訊號統計、人聲合規檢查;新版 RM 只作訓練目標，不當獨立證據。
- **統計:**同 prompt、同種子配對，用 prompt bootstrap CI。

## 非時間延伸研究(Studies 1–7)
| # | 研究 | 數學 / MC / 實資料(舊 RM) | GPU 驗證 | 正式驗證(新版 RM) |
|---|---|---|---|---|
| 1 | Group size G = 2…32 | 完成(第一輪) | Phase 20 G-bench(生成效率、VRAM);Phase 21 梯度庫(子抽樣) | Pending |
| 2 | Shrinkage advantage 與其他 estimator | 完成(第一輪);20 題重跑中 | Phase 21 梯度庫 | Pending |
| 3 | Best-of-N(N = 1…32) | 完成(理論 + 預先登記預測 + 20 題候選池探索) | 擴池到 N = 32(規劃中) | Pending |
| 4 | Adaptive group size | 完成(第一輪);結論是維持固定 G(NEGATIVE) | Phase 21 梯度庫(離線模擬) | Pending |
| 5 | Reward uncertainty | 完成(第一輪);20 題重跑中 | Phase 21 梯度庫(MC-dropout) | Pending |
| 6 | Adaptive reference constraint(只做全域，不做時間) | 完成(第一輪) | 用既有 30 秒 log(PDA6 / DMA6 / PD3A6);不另開 GPU | Pending |
| 7 | Prompt sampling | 完成(第一輪);splits v2 重跑中 | 離線 | Pending |

## 30 秒 Temporal(Track B,不混用)
- 結果與預先登記判讀在 `track_b_s46/` 與 `../milestone/BENCHMARK.md`。
- 剩下的 seed-42 factorial / drift-match 項目在等 RTX 5090。
