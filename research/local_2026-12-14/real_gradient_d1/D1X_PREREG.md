# D1-ext 預先登記(REAL gradient;2026-12-14,在任何 D1-ext 資料產生之前寫定)

## 目的
D1(每個 checkpoint 6 組 prompt)的結果只能描述，標準誤太大:
- 在 A3_2560,尺度不變的 λ*(b = 0) = 0.52 ± 0.70,κ̂ = 1.9 ± 2.0;
- sign-flip p 值的解析度只有 1/32。

D1-ext 在同一個 checkpoint 用新的 prompt 組，驗證或否證 D1 看到的模式。

## 設計
- **Controller 項目:** `d1x_gram_s45_A3_2560`。
  - 硬體與 D1 相同(RTX 5070 Ti);code snapshot、prompt pool(reference_gradient)、prompt 順序、取樣種子、timestep 與 noise 也都相同。
  - 重用 D1 已審查的 `d1_core.py`,逐 byte 相同。
- **Prompt 組:** 依同一固定順序取第 0 到 G−1 組。
  - 12 ≤ G ≤ 48:時間不夠時至少完成 12 組後提前停止，實際的 G 寫進 outcome。
  - **驗證集 = 第 6 到 G−1 組**(新資料)。第 0–5 組就是 D1 的那 6 組，只用於再現性檢查與輔助的合併分析。
- **Gram:**
  - 組內為精確內積，跨組為 CountSketch(k = 2^16)內積，是不偏估計。
  - 在已完成的 D1 init 與 A3_2560 兩個檔案上，這種混合 Gram 重現每個 D1 統計量的誤差都在 0.03 個 jackknife SE 以內(`results/sketch_validation.json`)。
- **算力:**
  - 一個 30 分鐘的 5070 Ti slot,實際約 20–25 分鐘。
  - 計入既有的 diagnostic 上限 150 分鐘:已用 80 + A6_2560 保留 40 + D1-ext 30 = 150。
  - **不增加任何預算。**
- **分析:**
  - 程式為 `code/d1_analysis.py`,登記時 sha256 前 16 碼 60d269025476f621。
  - 執行 `python d1_analysis.py OUT.json d1x_gram.pt --groups 6:48`。
  - n > 16 時 sign-flip 改用 Monte Carlo(B = 20000,固定種子)。
  - 判斷標準:z = 估計值 / jackknife SE。

## 預測(依據 D1 的 n = 6 描述性結果;不論結果如何都會全部報告)

| # | 主張 | 支持的判準 | D1 n = 6 的數值(A3_2560) |
|---|---|---|---|
| P1 | 就變異而言 λ = 1 大於最佳值(RB4′) | κ 可估(A3 平均的 sign-flip p ≤ .05),而且 λ*(b = 0) + 2·SE < 1 | 0.52 ± 0.70(不可判定) |
| P2 | 局部項帶有訊號，placebo 沒有 | L 平均的 p ≤ .05,且 L_perm 平均的 p > .05 | p = .094 / .312 |
| P3 | RM 尾段視窗是局部耦合 | tail_diag 的 z > 2 | 0.0034 ± 0.0011(z = 3.1) |
| P4 | 尾段視窗與主體生成反向耦合 | tail_offdiag_row 的 z < −2 | −0.0028 ± 0.0037(z = −0.8) |
| P5 | RB2 的局部項為正 | Delta_local 的 z > 2 | 0.0039 ± 0.0018(z = 2.2) |
| P6(描述) | λ = 0.5 的 SNR 高於 λ = 0 與 λ = 1 | 只報告三者的 snr 排序 | 0.218 vs 0.116 / 0.193 |
| P7(描述) | 區塊 λ*:第 4 區塊 > 0、第 5 區塊 < 0 | 只報告正負號與 SE | 0.91 / −1.13 |
| P8(補登，見下) | 尾段獎勵的抵銷：在全域 credit 下，尾段獎勵沿 A3 方向的淨耦合大部分被負的非對角項抵銷 | tail_cancellation − 2SE > 0.5 | 0.84 ± 1.01(init 1.03 ± 1.01) |
| R1 | 再現性 | 第 0–5 組的組內精確 Gram 區塊與 D1 檔相比，相對 Frobenius 差 ≤ 0.05(允許 bf16 decoder 的非決定性) | — |

**P9 補登(2026-12-14 14:00 台灣時間;D1-ext job 1478 仍在執行，還沒有寫出 d1x_gram.pt。我只在 log 中看過第 17–18 組的平均獎勵與重建誤差，與 P9 的統計量無關):**
- **依據:** 探索集(第 0–5 組，n = 6)上，尾段防護局部 credit 在 A3_2560 的 snr = 0.117,A3_blk = 0.116,A6_blk(λ = 1)= 0.210。也就是 A6 的 snr 增益幾乎全部來自最後一個 5 秒區塊的局部 credit。
- **定義:**
  - Δ_full = snr(A6_blk, λ = 1) − snr(A3_blk);
  - Δ_guard = snr(A6_tailguard, λ = 1) − snr(A3_blk);
  - A6_tailguard 是局部項在最後一個區塊乘 0、再做列中心化(`adaptive_offline.lever_weights`,c = 0 只在最後一個區塊)。
  - 都用同一個 5 秒區塊近似(單位區塊向量)計算。
- **預測 P9:** (Δ_full − Δ_guard) − 2·SE_jk > 0,而且 Δ_guard < Δ_full / 2。
  - SE_jk 是對確認集各組做 group jackknife,實作在之後加入的 `d1x_tailguard.py`,定義以此處為準。
- **程式(14:03,D1-ext 仍無輸出時固定):** d1x_tailguard.py sha 前綴 12788088458e13e3、adaptive_offline.py 2f3dbd085f21a3da、R1 / sketch 檢查 d1x_checks.py 039839a89ae9d955。
  - 探索集 A3_2560 的值:Δ_full = 0.094 ± 0.124,Δ_guard = 0.002 ± 0.038,差 = 0.093 ± 0.090(n = 6,P9 尚不成立)。
- **解讀限制(先寫定):** snr 是用 RM 量的，會把 RM 偏差也算成訊號(RB4′-SNR 引理)。所以 P9 成立只表示「局部 credit 的 RM 梯度效率增益集中在尾段區塊」,不能說明那是偏差還是品質。

**P8 補登紀錄:**
- P8 是在 2026-12-14 約 13:45(台灣時間)D1-ext 尚未部署、也還沒有任何 D1-ext 資料時加入。依據的是第 0–5 組(探索集)。
- 統計量 tail_cancellation = −tail_offdiag_row / tail_diag,也就是 J^u 最後一列的非對角和除以對角。
- 程式:`d1_analysis.py` sha 前綴 58fe31d4e722989d,只新增 tail_row_total 與 tail_cancellation 兩個輸出，其餘不變。
- P1–P7 的定義不變。

**樣本數門檻(依獨立審查的首要意見補登，同樣在 D1-ext 尚無資料時寫定):**
- launcher 的 GROUPS_MIN = 12 只是讓作業不失敗的下限。
- 若完成的組數 G < 22(新組 < 16),P1–P8 全部只當描述性結果，不做確認性判定。
- 另外在 R1 旁報告 sketch 誤差：用存下的 bf16 sketch 重算組內區塊，再與精確的組內區塊比較。jackknife SE 不含 sketch 誤差。

## 解讀限制(先寫定)
- 所有量測的都是**整個 RM 的耦合**(品質加偏差),無法單獨分出 RM 偏差(RM_ROBUSTNESS H-loc)。
- 只有一個 checkpoint、一個訓練種子；結論不能外推到其他 checkpoint 或訓練長度。
- P1 成立只代表「方向品質的變異面」支持 λ < 1。
  - 步長是否由學習率吸收是未經測試的假設(RB4 §5 第 0 點)。
  - 不能直接推論 λ = 0.5 的訓練結果會更好。
- 若 P1 成立，下一步是提出 λ = 0.5 的配對訓練臂(需另列算力並取得使用者核准);若不成立,λ = 1 維持原狀。
- 不會因結果改動判準、子集或分析程式。若分析程式有 bug 修正，舊版與新版的結果都會報告。
