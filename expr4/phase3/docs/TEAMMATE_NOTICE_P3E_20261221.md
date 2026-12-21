# Phase 3 Extension 通知與同意請求(2026-12-21)

你好，這是關於你設計的 Phase 3(R0/R1/R2)。

## 1. 原始 Phase 3:完全照你的規格，不會修改
- R0/R1/R2 在 seed 42 下各 50 updates 都已完成(S1–S3 全部 PASS)。100-prompt 正式 test 正在跑，預計今天 13:30–14:00 完成。
- validation(20 prompts)結果:三組從 u10 到 u50 都幾乎沒離開 Base。
  - |ΔM3| ≤ 0.02、|Δz_AB| ≤ 0.015、|ΔCLAP| ≤ 0.005、|ΔKL| ≤ 0.03、FAD 9.31–9.39(Base 9.31)。
  - LoRA 相對位移約 2e-4。
  - 這與預註冊預測的「很可能是 null」一致。原因是 LR 4e-5、c_ref 1、50 updates 的總移動量只有 Phase 2 c=1 的約 1/10。
- 原始的 50-update 實驗、checkpoint 與正式結果都不會被修改或覆蓋。

## 2. 想請你同意的獨立延伸研究(Phase 3 Extension,前綴 `P3E_`)
所有延伸都從 u50 的狀態複製一份到新資料夾，再繼續訓練。原始 run 資料夾只讀不寫，也有測試確認它沒被改動。設定完全不變:LR 4e-5、c_ref 1、EMA .99、4×4、4 timesteps。

| 項目 | 內容 | 預估(RTX 5090) |
|---|---|---|
| A. 延長 | R0/R1/R2 一起從 50 延長到 100。若預先寫好的機械 gate 通過，再延長到 200 | 到 100 約 2.5 h;到 200 再加約 4 h |
| B. Audiobox-only 控制組 | 新增 R3 = z_Audiobox,協定與 R0–R2 相同(同一 calibration、0→50,之後一起延長) | 約 1 h + 延長 |
| C. 多 seed | R3 的 s43/s44,以及延長部分的 s43/s44,都由預註冊 gate 決定是否執行 | 視 gate 而定 |
| D. Raw/EMA 比較 | 在延長的 checkpoint 上同時評估 raw 與 EMA(5070 Ti) | 每個 checkpoint 約 0.5 h |
| E. Matched effective update 分析 | 用 LoRA 位移與 AdamW 有效更新量(而不是 update 次數)對齊比較各組，以及 Phase 2 NFT | CPU 分析 |

## 3. 已經部署、請你知悉的項目
- R0/R1/R2 的 s43、s44(各 50 updates,與 seed 42 完全相同的協定，只有 seed 不同;各自獨立資料夾)。
- 這部分在使用者先前的指示下已經部署，會在 seed 42 的 test 結束後開始(約今天 14:00)。它不會修改原始結果。如果你不同意，請告訴我們，我們會停止它。

## 4. 請回覆
請針對 A–E 逐項回覆「同意 / 不同意 / 想修改(請說明)」。我們只會部署你同意的部分，你的同意也會記錄在部署紀錄中。
