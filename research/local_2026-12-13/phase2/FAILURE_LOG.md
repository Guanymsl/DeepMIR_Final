# Phase II 失敗紀錄(保留所有失敗,不隱藏)

| 時間 | 項目 | 失敗 | 原因 | 處理 | 影響結論嗎 |
|---|---|---|---|---|---|
| 10:27 | m1 smoke(MuQ) | FileNotFoundError(找不到 model.safetensors) | 本機快取只有 `pytorch_model.bin` | 改用 torch.load 讀 pytorch_model.bin,沒有重新下載權重 | 否 |
| 10:28 | m1 smoke | ValueError(出現非 development 的 clip id) | 資料守門只允許 development ids,但 Codex 里程碑音訊用的是 gradient_eval(訓練期驗證池)ids | 確認 gradient_eval 不是最終確認集(301–600)後,允許集合改為 DEV ∪ gradient_eval;最終確認集的候選檔從未讀取 | 否;守門正常運作 |
| 本 session | 合成 s1 smoke | 高耦合與低耦合沒有差異 | 「高耦合」只共用 MLP,沒有共同自由度 | 加入共用 log_gain 參數後重跑 smoke | 否(正式 grid 在修正後執行) |
| 本 session | drift monitor 測試 | 串流版與離線規則不一致 | 第一版用 log-dev z-score,和 T1 規則不同 | 改寫成與 `t1_trigger_cv.fire` 相同的規則;33 個 run 逐一相同 | 否 |
| 本 session | p0 精簡表 | `KeyError: 'noise05'` | joint/perm 列沒有這個欄位 | 改用 `.get` | 否 |
| 本 session | adam_scaling_check | 對字串做 round | 列印格式錯誤 | isinstance 檢查 | 否 |
| 本 session | s1_analysis floor 段 | `KeyError: 150` | floor grid 每 20 次更新記錄一次,沒有 150、250 | 改成有記錄的更新點 | 否 |
| 本 session | r1_offset_invariance | generator 被當成 list | `groups()` 是 generator | 改成 list comprehension | 否 |
| 本 session | r1 轉換的噪音 RNG | 噪音實現值無法逐位元重現 | seed 用了 Python `hash(id)`,每個程序有不同 salt | 已記錄;條件效果用 216 段平均,不依賴單一實現值。m3 改用 `zlib.crc32` | 數值會有小幅抽樣差異;方向與 CI 不受影響 |
| 本 session | A12 登入 | Git Bash 的 ssh 與 WSL 都被拒(publickey,password) | 金鑰有 passphrase,只有 Windows OpenSSH agent 有解鎖的金鑰 | 使用者自己加入公鑰;改用 Windows OpenSSH client。沒有代輸密碼,沒有讀取 agent 檔案 | 否 |
| 本 session | 合成模型的限制(負面結果) | 沒有重現真實 A6 在 2560 的長期劣化 | 小模型沒有對應機制 | 在結果與交接中明寫:合成結果不能用來判斷退火能否挽回長期傷害 | 是,限制了 λ 下限建議的證據等級 |
| 本 session | 外推回測(負面結果) | R1 A6 中止點預測 288–332 首,實際 244 首 | 對數擬合偏晚 | R2 低 LR 的中止預測標示為偏樂觀 | 是,中止風險應更高 |
| 本 session | Adam v̂ 落後假說(負面結果) | 用日誌梯度剖面驅動的 Adam 模擬無法解釋超二次成長(原始 R2 兩臂比值 0.82–0.93;所有臂 0.78–1.08) | — | 假說被削弱,列入分類 5 | 是 |
| 11:55 | 命題 W1′(獨立驗收發現) | 最佳尾段權重寫成 0.30 | 推導漏了前段–尾段雜訊的交叉項 2wC(相鄰秒高度相關) | 更正為 w* = (S_b − 4C)/[4(S_t + 36B) − C]:0.18(估計 s²)到 0.28(修正去均值偏誤);已用暴力格點搜尋驗證 | 是:「與 0.25 一致」降級為「0.25 在理論範圍內、同一量級」 |
| 11:55 | 命題 L1(獨立驗收發現) | 宣稱「真實 reward 結構下對齊度在 λ ≈ 0.5 最高、λ = 1 不是最佳」 | 統計量假象:iid 資料上同樣在 0.5 附近最高(跨組 σ 不同的合併 Pearson) | 撤回這個宣稱;handoff 不再用它支持下限 0.5 | 是:撤回一個支持理由 |
| 11:55 | 措辭(獨立驗收發現) | R2「主因是步數少」、calib70 基準寫錯(應為相對 A3)、「尾段差 < 0.02」、尾段佔比「一半到三分之二」、T1「結構性」 | 寫作時過度推論或抄錯基準 | 逐項改寫,數字改為由 log 重新核對 | 部分:R2 改為非因果敘述;T1 改為只有定性結論 |
