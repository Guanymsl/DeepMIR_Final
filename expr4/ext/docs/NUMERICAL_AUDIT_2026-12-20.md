# 數值一致性稽核(2026-12-20)

範圍:(A)正式 NFT s42 與 s43/s44 的 `reference_deviation` 差兩個數量級；(B)`P2_B3_DDPO_s42_R04` 的 gradient linearity FAIL(.107 > .05)。

本文件是 CPU 階段(既有 log、JSON、程式、toy model)的結論。GPU checkpoint 診斷由 wave 25s 預註冊(`PHASE2_W25S_NUMERICS_PREREG.md`),結果未出前標 PENDING。原始紀錄一律保留；正式 R04 FAIL 不改標。

## 結論摘要

| | 結論 | 證據等級 |
|---|---|---|
| A | **不是 logging bug。** 公式、程式、fingerprint、frozen hash、量測時點都相同，前 100 輪各 seed 同量級。「1.3–1.7 對 .006」比較的是**單一輪、單一 prompt、on-policy** 的值：s43 在第 191 輪也到過 .66,第 101–200 輪的中位數 s42 .0057–.0070、s43 .0106、s44 .0036。固定 Base bank 上第 200 輪的 velocity MSE:s42 .0316、s43 .0234、s44 .0130(1.35 倍)。**真實差異**:s42 從第 ~180 輪起持續停在高 on-policy drift 區(MA20 .27–.48),s43 只短暫進入，s44 沒有；這與 s42 品質退化較大(ΔFAD +11 對 +4.6/+2.7)一致。 | log 與既有 B3 bank:CONFIRMED(描述性)；統一指標 25s:PENDING |
| A′ | **跨方法的指標不一致是真的。** DDPO 的 `reference_deviation` 是 KL = κ_j·MSE(t=.92 時 κ ≈ .00275),NFT 的是 MSE,兩者同名但量不同；報告管線的 `drift_last` 欄把兩者混在一起。用相同單位(固定 bank 上的 velocity MSE)比較，第 200 輪 NFT 弱 reference 是 .013–.032,DDPO 是 .0029–.0034(R04 為 .020):相差約 4–10 倍，不是 log 欄位看起來的 10⁴ 倍。 | CONFIRMED(程式 + B3 JSON) |
| B | **根因候選：bf16 autocast 下 backward 不是精確線性。** 真實更新對 L_pol + c·L_kl 做一次 backward;分解是兩項分開 backward 再用 fp32 相加。c=0 時所有 item 誤差恰為 0,所以 forward、policy backward、fp32 `.grad` 累加、RNG、buffer 重設、graph 都逐位元相同。c>0 時所有 item 約有 1.3% 的誤差，且與 c 無關;CPU toy 重現了這個特徵(fp32 約 6e-7,bf16 約 5e-3)。失敗格放大到 .107 的機制尚未確認(toy 沒有重現放大)。 | 基線機制:SUPPORTED(資料 + toy);失敗格放大:PENDING(25s 重放) |

## A1. 數學與程式差異表

| 項目 | NFT trainer | DDPO trainer | AR 控制器 | 報告 `drift_last` | B3 checkpoint 診斷 | 25s 統一指標 |
|---|---|---|---|---|---|---|
| 量 | (v_θ−v_ref)² | (μ_θ−μ_ref)²/(2σ_j²) = κ_j·(v_θ−v_ref)² | NFT 欄位 | NFT 或 DDPO 欄位(混用) | `mse_sde`／`msefwd`:(v_θ−v_ref)²;`kl` | (v_θ−v_ref)²,另附 sum／L2／相對值 |
| 元素化簡 | frames×channels 平均 | 同左 | — | — | 同左 | 同左；D_sum = D_mean×frames×channels |
| 樣本化簡 | G=4 clip × 每 clip 4 個隨機 timestep(50 步 grid) | 同左(SDE 狀態) | 最近 `window` 輪平均 | 最後一輪 | 固定 grid [4,17,31,43] × 固定 bank | 固定 8 timestep × 8 prompt |
| 輸入分布 | 該輪 policy 自己的 clean latent(1 個 prompt),前向加噪 | 該輪 rollout 的 SDE 狀態 | 同 NFT | — | 固定 Base 軌跡 | 固定 Base latent;另算 checkpoint 自己的樣本 |
| 量測時點 | `opt.step()` 前(更新 r−1 次) | 同左 | — | — | checkpoint(更新 r 次) | checkpoint(更新 r 次) |
| dtype | 輸入轉 bf16、bf16 autocast、輸出 `.float()`、fp32 相減 | 同左；KL 在 fp32 | — | — | bf16 | bf16(正式)與 fp32 |
| 底噪 | 約 1.5e-4(W25L)／1.7e-4(XM §0.2) | — | δ=6.06e-4 只比底噪高約 4 倍 | — | — | 25s 量測 |

各 checkout 的 `tnft/objective.py` sha 都是 ca4c737f4e。5 個 run 的 formal fingerprint 都是 6dd49a6579ea,frozen DiT／VAE／text encoder hash 也相同。

## A2. log 指標的各種摘要(第 200 輪 checkpoint 的 run)

| cell | seed | last | MA5 末 | MA20 末 | 第 101–200 輪中位數 | 最大值(輪) | 首次 >1e-2 | grad norm 中位數(151–200) | 固定 bank mse_sde(r200) |
|---|---|---|---|---|---|---|---|---|---|
| NFT c1e-4 LR1e-4 | s42(1686) | 1.47 | .664 | .467 | .00683 | 1.47(200) | 134 | .068 | — |
| | s42 rep2 | 1.26 | .46 | .266 | .00648 | 1.26(200) | 134 | .050 | — |
| | s42 rep3 | 1.67 | .651 | .48 | .00704 | 1.67(200) | 134 | .063 | — |
| | s42 R03 | 1.42 | .628 | .406 | .00573 | 1.42(200) | 115 | .043 | .0316 |
| | s43 | .00566 | .0716 | .0968 | .0106 | .66(191) | 82 | .026 | .0234 |
| | s44 | .00752 | .00842 | .00824 | .00358 | .0184(191) | 188 | .024 | .0130 |
| NFT c1 LR1e-4 | s42／s43／s44 | 3.5e-4／3.2e-4／4.6e-4 | | 4.4e-4／6.0e-4／3.4e-4 | 4.9e-4／5.7e-4／3.8e-4 | 8.3e-3／1.7e-3／1.1e-3 | — | .010–.013 | |
| NFT c1e-4 LR4e-5 | s42／s43／s44 | 3.6e-4／4.6e-4／3.8e-4 | | 3.8e-4／1.0e-3／2.9e-4 | 3.0e-4／6.1e-4／2.5e-4 | ≤ 2.1e-3 | — | .011–.014 | |
| DDPO β.04 LR6e-4(KL!) | s42 R04 | 3.2e-4 | 7.5e-4 | 1.75e-3 | 1.2e-3 | .0124(146) | 126 | .0016 | 見 A3 |

原始表：`refdev_logtable.md`(本機 scratch)；產生它的腳本只讀 `training_log.csv`。

## A3. 固定輸入上的比較(既有 B3 bank,bf16,第 200 輪)

| run | LoRA 距離 | bank `mse_sde` | bank `kl` | 該 run 最後一輪的 log 值 |
|---|---|---|---|---|
| NFT s42 R03 | 8.36 | .0316 | 2.9e-4 | 1.42 |
| NFT s43 | 8.01 | .0234 | 2.4e-4 | .0057 |
| NFT s44 | 5.68 | .0130 | 1.4e-4 | .0075 |
| DDPO s42 正式 | 17.6 | .00289 | 3.3e-4 | (KL) |
| DDPO s42 R04 | 17.7 | .0200 | 6.1e-4 | (KL) |
| DDPO s43 u600(第 200 輪) | 17.5 | .0034 | 3.7e-4 | (KL) |

- s42 的 log 值是它自己 bank 值的 45 倍。s43、s44 的 bank 值反而比 log 值大。
- 結論：兩個數量級的差距來自**輸入分布**,也就是 s42 後期自己生成的樣本，不是參數本身，也不是共同輸入上的函數。
- 限制：bank 只有 4 個 prompt × 4 個 clip × 4 個 timestep(64 個值;2026-12-22 更正：原寫「2 個 prompt × 4 個 clip」與 B3 JSON 不符，經數學線與獨立審查核對，見 notes/math_analysis_20261222/MATH_RESULTS.md Phase 2),取 SDE 狀態；s42 的 bank target 是同 seed 的 R03,不是 1686 本身(軌跡相同，見 A2)。25s 會用前向加噪的固定 bank,並同時算 checkpoint 自己的樣本。

## A4. 判定：logging bug 還是 training behavior
- **排除 logging bug**:同一份程式與 fingerprint、同樣的量測時點與 dtype、前 100 輪同量級，而且 4 個同 seed run 在相同輪數爆升。
- **單輪指標不穩**:每輪只有 1 個 prompt、4 個 clip、16 個隨機 timestep,逐輪 log-sd 為 .30–.81(W25L)。s43 第 191 輪的 .66 是同類事件。
- **真實行為**:s42 的 policy 從第 ~180 輪起生成的樣本離 Base 流形更遠；在這些樣本上 v_θ 與 v_ref 差很多。這是 on-policy 分布偏移，對應較大的品質退化。
- 25s 的機械分類(O1/O2/O3)會用統一指標正式判定。CPU 證據指向 O2,但在 25s 結果出來前不當成定論。

## B1. Gradient linearity 檢查清單

| 項目 | 狀態 | 依據 |
|---|---|---|
| FP32/BF16 | **主要候選** | LoRA master 是 fp32;DiT 輸入轉 bf16 並在 bf16 autocast 下計算；c>0 才出現誤差，且與 c 無關 |
| AMP／loss scaling | 排除 | 沒有 GradScaler(bf16 不需要)，程式中找不到 |
| gradient accumulation | 排除 | 真實更新把 16 次 backward 累加到 fp32 `.grad`,分解則用 fp32 平均；c=0 時逐位元相同 |
| clipping 位置 | 排除 | `clip_grad_norm_` 在所有 backward 之後、step 之前；所有格 s=1.00(norm ≤ .07 < 1.0) |
| 隨機 forward | 排除 | LoRA dropout 0.0;c=0 時逐位元相同 |
| RNG state | 排除 | noise 用固定種子 replay;c=0 時逐位元相同 |
| gradient buffer 重設 | 排除 | 每個係數都 `zero_grad(set_to_none=True)`;誤差不隨係數階梯累積 |
| autograd graph | policy 路徑排除；KL 合併方式待查 | 分解用一次 forward 加 3 次 `retain_graph`,真實更新每個 (clip, j) 一次 forward |
| reference 梯度大小 | 失敗格特殊 | pooled |g_kl| .0078(其他格 .0006–.0028),|g_pol| 是其他格的 15 倍 |
| 浮點抵消 | 疑似放大來源 | 逐 clip 抵消比：KL 2.5、policy 1.9;逐元素的抵消要等 25s |
| 相對誤差分母 | 不是小分母造成 | 失敗格 c=4 時 ‖post‖ ≈ .04,不小；25s 會報另兩種分母 |
| 逐參數誤差分布 | 未知 | 正式 JSON 沒有存；25s 量測 |

toy:`numaudit/toy_bf16_linearity.py`、`toy_amplify.py`(本機 scratch,會隨本稽核一起存入 repo 的 `ext/analysis/numaudit_toy/`)。

## C. 受影響的既有研究結論

| 文件／結論 | 影響 | 處理 |
|---|---|---|
| ROOT_CAUSE 矩陣：1686「drift／梯度爆增」歸為 optimization collapse | collapse 判定依據是品質(ΔM3、ΔFAD),不受影響；「drift 爆增」只在 on-policy 指標上成立，固定 bank 上 s42 不特殊 | 加註，不刪原文 |
| REPORT 大綱、SLIDES B4、ROOT_CAUSE:「drift 約第 156 輪加速」「refdev 20 輪平均 .309」 | 描述的是 on-policy log 指標，仍然正確，但不能讀成參數 drift | 加註「on-policy」 |
| 報告管線 `matched_lr` 表的 `drift_last_reference_deviation` | 單輪值，且同一欄混了 DDPO KL 與 NFT MSE,不能跨方法或跨 seed 比較 | 報告不引用該欄的跨方法比較；改用 A2／A3 的摘要 |
| B3 prereg「DDPO 的 drift 較小」 | 用相同單位比較仍成立(約 4–10 倍，R04 例外)，但差距遠小於 log 欄位顯示的程度 | 加註 |
| 25o 描述性 drift 曲線(LR 對 drift) | 跨方法要分開畫或換算單位 | 繪圖時分開 |
| AR(W25L/W25N)δ 的選擇 | δ 取自 c=1 三個 seed(沒有爆升、彼此一致)，單位與控制器輸入相同 → **不受影響**。限制:δ 只比 bf16 底噪高約 4 倍；控制器會對 on-policy 的單輪尖峰反應 | 列為限制 |
| Q4 結論 | 依據 GQ(CLAP/FAD/KL-PaSST/M3),不用 drift → 不受影響 | 無 |
| B3 主要分析 | R04 依 A2/C1 排除，照原樣；fp32 修正版另列一列，不併入 | 無 |
| 組員分支的 `abort_reference_deviation`(5 輪平均 > .05) | 依據的是 on-policy 指標；s43 弱 reference 第 191 輪的 .66 會觸發中止，但它的固定 bank drift 並不特殊 | 記入組員分支審查的待修項目 |

## D. 最低成本的驗證方式
1. 已完成、零 GPU:log 摘要(A2)、既有 B3 bank(A3)、程式比對(A1)、CPU toy(B)。
2. 25s lane 1(約 0.9 GPU-h,在 LOO 之後、凍結前):統一指標加上 B3 機制重放。
3. 25s lane 0(約 0.25 GPU-h):gate 確認後才跑 fp32 修正版 B3,可能在凍結後完成。

## E. 報告前要揭露的限制
- `reference_deviation` 是逐輪、單一 prompt 的 on-policy 量，尾部很重；最後一輪的值不能跨 seed 比較。
- DDPO 與 NFT 的同名欄位是不同的量。
- s42 的重跑都是同一個 seed。
- B3 在 bf16 下有約 1.3% 的固有非線性誤差；R04 第 200 輪那一格的 .107 是正式 FAIL,修正版診斷另列。
- AR 的目標只比 bf16 底噪高約 4 倍。
- 統一指標與機制重放在凍結時可能只有部分完成(標 PENDING)。
